# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""PACTOR-3 ARQ link layer — transport-agnostic stop-and-wait FSM.

Structure follows kestrel's generic ARQ FSM (``hfmodem.kestrel.arq.fsm``): the
five states, the connect handshake, stop-and-wait with per-cycle ACK/NAK, speed
(gear) adaptation and graceful disconnect are the same skeleton — both VARA and PACTOR are stop-and-wait/ISS-IRS/retry/gear-shift links.
The pattern is shared and the code is not: four state machines, four gearshift
rules, and a hoist that would abstract over protocols whose event vocabularies
differ rather than over drafts of one interface [ARCHITECTURE.md].

What is PACTOR-SPECIFIC here (bound to the measured PHY facts, spec.py):
  * CYCLE-LOCKED timing: the ISS sends exactly one data packet per 1.25 s ARQ
    cycle (3.75 s in data mode); the IRS answers with ONE 20-bit control signal.
    A receiver tracks that grid continuously from the connect and loses lock
    across an off-grid gap, so timing here is cycle-driven, not turnaround-timer.
  * CONTROL = the six 20-bit CS codewords (spec.CONTROL_SIGNALS), each sent DBPSK
    on tones 5 & 12. Semantics are published for CS3..CS6; the
    CS1/CS2 split ("used to acknowledge/request packets") is ours.
  * DATA sequence rides the STATUS BYTE mod-4 packet counter (spec.status_byte),
    NOT a separate marker byte. Memory-ARQ = the peer keeps soft copies of a
    failed packet and combines retransmissions (modelled here as a plain retry).
  * CONNECT is a PACTOR-1 FSK burst (shrike.pactor1). The link is PACTOR-1 until
    something upgrades it, and the upgrade is a DECISION, not a handshake: PACTOR
    has no capability field, no negotiation and no refusal, so capability is
    expressed by what a station transmits and a target has to be discovered by
    trying. This layer decides only WHEN -- `_on_ack`, once PACTOR-1 has carried a
    packet -- and `ptc.UPGRADE_TARGETS` decides which protocol and reverses the
    choice if the peer turns out to be speaking PACTOR-1 after all.

CHANGEOVER (ISS <-> IRS turnaround) — every Winlink session turns the link around
constantly, so this is the core of the link layer, not a garnish. Provenance,
kept explicit because a plausible guess here would pass a self-test and fail on
air:

  VERIFIED, ITU-R M.1798 / PT-III.pdf §4. The ISS asks to hand over by setting
  status-byte BIT 6, "indicates a changeover request", in a data packet; BIT 7
  "initiates the QRT protocol". The IRS takes the link by sending CS3, which
  "forces a break-in". Those are the only two changeover mechanisms on the wire.

  CS3 IS NOT A BARE BURST. "In contrast to AMTOR, CS3 is transmitted as head
  portion of a special changeover packet" -- it is the first 120 ms of the new
  ISS's own 960 ms packet, and the station yielding switches to receive on hearing
  it and reads the remaining 840 ms of that same transmission. A break-in is
  therefore emitted here as a PACKET carrying the `breakin` flag, not as a control
  signal, and an ISS that decodes one yields and then handles it exactly as the IRS
  would. The counter resets to 0 across the reversal. Both stations rotate the
  cycle grid by 960 - 120 = 840 ms in the same cycle; that half belongs to the PHY,
  see `onair._MasterGrid.reverse`.

  MEASURED, WS8EOC 2026-08-03 (data/evidence/ec59aa0aec8cf0025fb5e4ee854a70ff8ba2a8ccc71b4abe0bd9bcd18c8c9287): bit 6 is a REQUEST
  and nothing more. The ACK of the packet carrying it is not the turnaround
  itself: a real gateway acknowledges the packet and REMAINS the
  IRS. In every session that reached an acknowledged bit-6 packet, the peer went
  on emitting 120-135 ms control signals (CS2 repeated, then CS4) and never
  transmitted a packet — zero 960 ms bursts, zero CRC-valid frames, across every
  listening window — while this end had already switched itself to IRS. Both
  ends then hold the receiving role and exchange control signals until the
  retry budget ends the link: one acknowledgement, then death, six times in six.

  So the changeover on the wire is ALWAYS the IRS's CS3-headed packet, in both
  directions of intent. An ISS asking to hand over keeps the link — idle
  packets, bit 6 standing — until the peer's break-in arrives; an IRS that
  decodes bit 6 answers by scheduling its own break-in. The counter reset and
  the grid rotation then ride the one changeover mechanism there is.

  INFERRED — see unknowns.ARQ_CHANGEOVER. Each end keeps its own speed level; a
  break-in requeues the ISS's unacknowledged packet; and a turnaround lost on
  the air (a changeover packet that never decodes) strands both ends believing
  they are the ISS. Since the link is half-duplex on a cycle grid, both then
  transmit and neither can hear the other, so nothing on the wire can break the
  deafness: an ISS that exhausts its retries yields the link once and listens
  instead of aborting, and only aborts if the peer stays silent after that too.
  DEAFNESS IS THE PREMISE and the budget is spent on silence alone -- an ISS
  holding the channel for a peer it can hear every cycle keeps holding it, bit 6
  standing, however long the peer takes to break in. See `_on_nak`.

The FSM is pure logic driven by events (host commands, decoded RX frames, cycle
ticks) through the injected :class:`ArqIO`; it renders no waveform itself.
"""
from __future__ import annotations

from copy import deepcopy

from hfmodem.core.recording import contact_established, contact_ended, inherit_boundaries


import os

from enum import StrEnum
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Optional

from . import cipher, compress, pactor1, pactor2, spec
from .completion import Completion, then
from .ledger import PayloadLedger
from .p1arq import KeyedBlock, ReceiveTurn, RejectedBlock


def _owner_operation(method):
    """Optional PTC owner boundary; ordinary drivers retain direct event calls."""
    @wraps(method)
    def event(self, *args, **kwargs):
        scope = getattr(self.io, 'rf_scope', None)
        if scope is None:
            return method(self, *args, **kwargs)
        with scope(method.__name__):
            return method(self, *args, **kwargs)
    return event

# ---- control-signal semantics (spec.py) -------------------------------------
# CS index (0..5) -> logical ARQ event. The 20-bit codewords themselves are in
# spec.CONTROL_SIGNALS. CS3..CS6 are published verbatim; splitting CS1/CS2 into
# ACK and repeat-request is the reconstructed part.
#
# PUBLISHED, M.1798 §4, quoted in docs/protocols/pactor/pactor3.md §7: "CS3
# forces a break-in, CS4 demands an increase to the next higher speed level, CS5
# is a NACK asking for a repetition and a reduction to the next lower level, and
# CS6 toggles the cycle length". So CS4 raising the level is the specification's
# own direction. PACTOR-1 assigns CS4 by the sender's current baud rate.
CS_ACK        = 0     # CS1
CS_REQUEST    = 1     # CS2  (request repeat / keepalive)
CS_BREAKIN    = 2     # CS3  "forces a break-in" -- IRS takes the link [spec 4]
CS_SPEED_UP   = 3     # CS4  (acknowledge, and go one speed level faster)
CS_NAK        = 4     # CS5  (decode failed -> retransmit, drop a speed level)
CS_CYCLE_TOG  = 5     # CS6  (short<->long cycle)

P1_SPEED_LEVEL = 0
"""What the PACTOR-1 seam reports as a decoded packet's speed level.

PACTOR-1 has no speed ladder. `rxfront._p1_packet_event` reports level 0
and passes the decoded baud rate separately. CS4 acknowledges a good 100 Bd
block and requests 200 Bd, or rejects an unread 200 Bd block.

`onair._SessionRx._p2_packet` reported it for a PACTOR-2 frame too, on the
grounds that a station which cannot key PACTOR-2 has no gear to ask a PACTOR-2
peer for. It keys one now, so the frame's own level travels and `P2_LADDER` is
what the gear commands are counted against."""
_CS_NAMES = {CS_ACK: "ACK", CS_REQUEST: "REQ", CS_BREAKIN: "BRK",
             CS_SPEED_UP: "SPU", CS_NAK: "NAK", CS_CYCLE_TOG: "CYC"}

SEQ_MOD = 4                      # status-byte packet counter is mod-4 [spec 4]

ISS, IRS = "iss", "irs"

ENTRY_RUNGS = ("template", "burst", "data", "p4chirp", "p2sl1")
"""What `ArqConfig.entry_ladder` may be built out of, described there."""

ENTRY_RUNGS_GROUNDED = {
    "burst": "it renders 1.074 s -- the packet plus a 205 ms acquisition "
             "preamble -- into a 1.25 s cycle against a 210 ms listen floor, so "
             "`_keyable_slot` cannot aim it at consecutive boundaries and it "
             "keys one slot in two. On 2026-08-26 a third party's receiver "
             "measured it taking 6 of the 15 cycles it spanned, with the tail of "
             "every one of the six running into the gateway's answer",
}
"""Rungs this station cannot key well enough to offer, and the measurement why.

A LINK GOES AS FAR AS BOTH ENDS ALLOW, and our own ability is one of the two
bounds. This is where that bound is written down, so that "as far as we can" is
a fact an operator can read rather than a claim. `check_entry_ladder` refuses a
ladder holding one of these, at the constructor and at the command line, and the
way to fly it again is to fix the rung -- or the cycle it has to fit in -- and
take it out of here."""


def check_entry_ladder(rungs) -> tuple[str, ...]:
    """The ladder, or a ValueError naming the rung and the arithmetic."""
    rungs = tuple(rungs)
    for r in rungs:
        if r not in ENTRY_RUNGS:
            raise ValueError(f"entry rungs are {', '.join(ENTRY_RUNGS)}; not {r}")
        if r in ENTRY_RUNGS_GROUNDED:
            raise ValueError(f"the '{r}' entry rung does not fly: "
                             f"{ENTRY_RUNGS_GROUNDED[r]}")
    if not rungs:
        raise ValueError("an entry ladder needs a rung")
    return rungs


@dataclass(frozen=True)
class Ladder:
    """The speed levels of one protocol: what a packet carries at each rung.

    The ARQ layer is protocol-independent everywhere except here. Chunking,
    the CS4 climb, the CS5 drop and the long-cycle ask all need a number that
    belongs to the waveform the link is in, and `spec.SPEED_LEVELS` holds only
    PACTOR-3's six rungs. PACTOR-2 has four rungs and smaller fields at every one of them --
    32 bytes at speed level 3 against PACTOR-3's 59, and 156 long against 276 --
    so a PACTOR-2 link chunked to PACTOR-3's table hands its renderer nearly
    twice what the field holds and settles all of it. `PactorArq._sent` is what
    caught that same fault inside one protocol, and it can only report a
    truncation the seam admits to.

    `payloads` is `(short, long)` per rung, `long` None where that rung has no
    long frame at all. `top` is the highest rung this station will CLIMB to,
    which is not always the last of them. `entry_sl` is where a phase of this
    protocol opens, or None to take `ArqConfig.entry_sl`.
    """

    protocol: spec.Protocol
    payloads: tuple[tuple[int, Optional[int]], ...]
    top: int
    entry_sl: Optional[int] = None

    def payload(self, sl: int, long: bool) -> int:
        short, extended = self.payloads[sl - 1]
        return extended if long and extended is not None else short

    def long_frame(self, sl: int) -> Optional[int]:
        return self.payloads[sl - 1][1]


P3_LADDER = Ladder(
    spec.Protocol.PACTOR3,
    tuple((lv.payload_short, lv.payload_long)
          for lv in spec.SPEED_LEVELS.values()),
    top=6)
"""PACTOR-3's six rungs, `spec.SPEED_LEVELS` read as a ladder.

All six levels carry the published long field. SL1's 36-byte case-0 waveform
is independently checked by the SCS monitor on four valid fields in both
carrier orders, with four bad-CRC controls rejected.
A CS6 grant must retain the negotiated cycle even at the lowest level."""

P2_LADDER = Ladder(
    spec.Protocol.PACTOR2,
    tuple((short.crc_bytes - 3, long.crc_bytes - 3)
          for short, long in zip(pactor2.PATHS, pactor2.PATHS_LONG)),
    top=3, entry_sl=1)
"""PACTOR-2's four rungs, off the frame geometry: 5/14/32/59 short and
36/76/156/276 long, the field less its status byte and its CRC.

TOP IS 3 AND THE LADDER HAS FOUR. Shaped speed-level-4 short and long renders
decode through `p2rx` in both carrier arrangements. No off-air SL4 recording
exists; no independent decoder has positively decoded SL4; independent trials
were silent and inconclusive (CANNOT SAY). `_gear_cs` may not ask a peer for it.
The rung stays in the table because a peer may transmit at it and the receiver
reads the level off the frame marker either way.

ENTRY AT THE FLOOR, which is not what `ArqConfig.entry_sl` does for PACTOR-3.
That constant is 3 because levels 1 and 2 are not acquirable from a standing
start -- level 1's header block is the variable header alone. PACTOR-2 keys a
nine-pulse frame marker in front of every burst and `p2rx.find_markers` reads
the level AND the frame length back off it at any rung, so the reason does not
reach here: the floor is DBPSK on both carriers, it is the most robust rung
there is, and CS4 climbs off it."""


LADDERS = {spec.Protocol.PACTOR2: P2_LADDER, spec.Protocol.PACTOR3: P3_LADDER}
"""Which ladder a link in each protocol chunks to. PACTOR-1 has none -- it has a
bit rate, and `ptc.PtcHost._p1_field` overrides the field size outright -- so a
PACTOR-1 link keeps whichever ladder it last held, exactly as it keeps a stale
speed level."""


LONG_TICKS = 3
"""Grid slots to one long ARQ cycle: 3.75 s is exactly three of the 1.25 s short
cycle, so the driver keeps ticking on the short raster and this layer acts on
every third tick while the link runs long. The reference session keeps one
raster across both lengths -- its long-cycle packets sit on the same phase
comb as its short ones, 3.750 s apart (PIII_Complete_1, 17.86 through 51.62 s)
-- which is what lets the cycle length change without a resynchronisation.
"""

UPGRADE_SILENCE_CYCLES = 4
"""Consecutive unanswered cycles after an upgrade before falling back.

SILENCE IS THE ONLY REFUSAL PACTOR HAS. There is no capability field, no
negotiation and no codeword meaning "I cannot do that" -- a station declines a
mode by never transmitting it -- so a peer that could not follow an upgrade tells
us by going quiet, and nothing else. Both ends are then keying waveforms the
other is not reading, and the link is dead in both directions with nothing on the
air to say so. 83 of 558 Winlink PACTOR channels are PACTOR-2 only and cannot
follow a PACTOR-3 upgrade at all, so this is a third of the network rather than
an edge.

AND IT IS THE WHOLE OF THAT DECISION -- which is what it was written to be and
was not. `ptc.PtcHost._follow_peer` reads a PACTOR-1 frame on an upgraded link as
the peer's contradiction, and a peer that answers at all reached it first: on the
cycle after the upgrade, with a codeword it had built from the cycle before, so
the target was ruled out before the peer had seen a single PACTOR-3 frame and
this count never ran. `ptc.PtcHost._stale_pactor1` now holds the contradiction
back until the far end has been heard in the protocol the upgrade moved to, and
the PACTOR-3 packet repeats into the count until then. Those repeats are what
memory-ARQ is for -- a receiver combines its looks at a marginal frame, and one
look is the least a new waveform can be acquired on.

FOUR, and it is the protocol's own number for this shape of decision -- a rate
change the peer may not be following, backed off on silence alone. It is
hf-pactor's `PACTOR_RETRY_HISPEED`, the budget its 200 Bd states run on against
thirty before a link is dropped altogether (pactor1-timing.md §4, which carries
which role spends which). One silent cycle is ordinary on HF; four in a row, from a
station that owes a control signal EVERY cycle, is not. It is also deliberately
below `ArqConfig.max_retries`, so the fallback is spent before the
yield-and-listen recovery, which cannot help against a peer that simply cannot
read us. It is also what a PACTOR-1-only peer costs, once per link: four cycles
of a waveform it cannot read, and then PACTOR-3 is ruled out and the link is
PACTOR-1 for the rest of the contact.

It counts only while an upgrade is UNCONFIRMED: any decoded frame that reaches
the FSM disarms it, so a fade later in the session cannot flap a link that was
working. A PACTOR-1 frame inside the window is not one of those and does not
reach here at all. Presence alone (`note_peer_heard`) does not disarm it -- a
peer we can hear and cannot decode after an upgrade is precisely the signature
this exists for.

It is not the only way the window ends, and the other one is not silence at all:
see `note_upgrade_unread`. This count is spent on quiet cycles only."""

ENTRY_GRANT_CYCLES = int(os.environ.get("HFMODEM_ENTRY_GRANT_CYCLES", "14"))
"""Legacy request allowance for P2/uninvited upgrades and P1 grant credit.

Granted P3 entry is excluded: the peer's request train keeps it alive until
observed quiet or an operator close. This value is not a stock caller limit.
"""

ENTRY_PEER_QUIET_CYCLES = 36 + 5
"""Consecutive reply windows, each captured whole and empty, that end a granted
P3 entry as a link failure.

WS8EOC's Aug 26 recording holds 36 grant cycles (48.351..92.070 s); its Sep 27
sign-off starts one cycle after the last word and lasts 3.9 s. So this many
empty windows after the LAST activity outlast a gateway's whole request train
and its ID. A corpus-derived local timeout, not a stock caller retry limit.
"""

ENTRY_FORM_GRANTS, ENTRY_OTHER_COPIES = 8, 2
"""Repeated grants on the entry's own request phase, then copies keyed on the other.

Nineteen in twenty entries that were ever read were read by the eighth copy."""

P1_LINK_TIMEOUT_CYCLES = 70
"""Cycles with nothing decoded that end a PACTOR-1 link."""

UNREPAIRED_BUDGET = 2
"""Packets that reached us and would not decode, answered with a NAK before the
link is ended deliberately.

The NAK is right and it is what PACTOR gives us: memory-ARQ keeps the samples,
the peer sends the packet again, and a fade over one packet is repaired. What was
missing is the end of it. A repeat that fails the same way is no longer the
channel's fault -- it is this receiver's, and the peer cannot mend that by
transmitting more of the same. Left unbounded it also blinded the budget that
would otherwise have caught it: a bad-CRC packet sets `_rx_this_cycle`, which
zeroes `_silent_cycles`, so a peer whose every packet was unreadable read as a
perfectly live link for as long as it kept keying.

Two, for the reason the count is consecutive: the first repeat is the one worth
asking for and the second is the benefit of the doubt. Past that we are spending
a shared band, and a gateway's transmitter as well as our own, trading NAKs for
nothing.
"""

P3_CRC_WAIT_TICKS = 96
"""120 seconds of P3 receive time without a valid packet, even with carrier."""

GOODBYE_CYCLES = 4
"""Repeats of the QRT packet against a peer that has stopped answering.

A LINK THIS END GIVES UP ON IS STILL UP AT THE OTHER END, and PACTOR gives the
far station nothing to time that out with: the only figure in the corpus is the
30 s of grid extrapolation a station will still answer a late QRT across
(pactor1-timing.md §5), which bounds how stale a goodbye may be and not how long
to wait for one. So a peer left without it holds the channel until an operator
ends the session by hand -- WS8EOC spent 34 cycles asking a vanished station for
its next packet on 2026-08-03 and then signed off in CW.

Four cycles is five seconds, well inside the 30 s the far end will still answer
across, and the same cap `onair.QRT_CYCLES` already puts on a host-commanded
teardown. Counted in cycles from the QRT reaching the air (`on_cycle`) rather
than in retries of the packet carrying it: a peer that breaks in takes the link
back and clears that packet with it, so a retry count is not a clock the far end
cannot stop. P3 pauses this count while the peer sends valid packets.
"""

# Local liveness policy, independent of SCS MAXTry/MAXDown.
P3_HANDOVER_ATTEMPTS = 6

P3_REPEAT_COPIES = 36  # Legacy import compatibility; repeats never trigger QRT.

P3_CS4_PARITY_REPEATS = 2
"""First CS4s `p3_cs4_parity` holds on an even counter before it takes the
next as acknowledgement."""

P3_CS6_HOLD_REPEATS = 12
"""Repeated CS6 answers one frame may draw under the stock speed policy.

The one stock IRS that repeated CS6 gave up after 12 (0920-1038:331-692); the
hold below is otherwise unbounded mid-session and would outlive the peer.
"""

P3_CS6_CLOSE_REPEATS = P3_CS6_HOLD_REPEATS - 1
"""Held CS6s before closing with an unsettled packet and restore disabled.

Close one repeat before the gateway gave up so it can still hear our goodbye.
"""

P3_CS6_UNSETTLED_REPEATS = 6
"""Held CS6s that turn a provisional CS6 acknowledgement back into a repeat.

A CS6 after repeat requests may be the peer's acknowledgement or its own
change of cycle over a packet it never read. WS8EOC and W6IDS took that
counter (a distinct answer within 3 held CS6s, 11-17 and 11-25 01:45Z);
VE3KPG 11-25 13:43Z held CS6 over the next counter 35 times and left. Six
holds clear the first and leave room before the 12 WS8EOC held for in its
11-07 and 11-08 losses.
"""

P3_CS6_TAIL_ECHOES = 2
"""CS6s in consecutive cycles over our short retries that release the tail.

The peer answers a duplicate with the word it answered the original with, so
a CS6 over a short copy of a field it took is that CS6 again, and it breaks in
only once a new counter arrives. WS8EOC 12-05 05:33Z sent FF within two
cycles of our first new counter, after seven such CS6s; KB2PCN-8 12-08 15:17Z
echoed 57 until the link died, holding a message it had already forwarded. A
repeat request between them says the peer lacks the field (K4MSU 12-03
05:11Z), and starts the count again. A peer that took a short copy instead
answers it CS2, which also starts the count again.
"""

P3_CS6_DOWN_REPEATS = 5
"""Repeated CS6s after which the same packet is keyed one level lower.

A receiver that cannot read the frames its CS6 switched us to keeps answering
CS6, sends no CS5, and lowers its own level. The stock sender lowers one level
once that CS6 has repeated for more than four cycles, and again after five
more. N5TRS 20 m 12-19 17:15Z answered our SL3 short idle CS6 30 times with
no CS5, and never took the turn to send FF for a message the CMS already had.
"""

P3_CS6_REFUSED_PACKETS = 2
"""New packets an IRS answers without CS6 after the peer repeated one unchanged.

CS6 has no answer meaning "no": a peer that does not take it repeats the
packet on the cycle it was on. On 11-21 our asks for LONG drew that repeat 19
times in 9 runs, and in 7 of the 9 the ask on the very next packet was
honoured, so the wait has to be short; each packet it spends at SL1 short
costs about 0.7 s against SL1 long (5 B a 1.25 s cycle against 36 B a 3.75 s
one). K4MSU 044429Z:2014-2789 refused 10 in a row: every new packet was
asked, each refusal cost a cycle and the clean run, so CS4 never came and 11
packets went at SL1 short. Two packets between asks puts a CS4
(`p3_speed_up_after` 3) on the fifth packet of such a run, one ask after the
first refusal, where one packet takes six.
"""

BREAKIN_GOODBYE_CYCLES = 2
"""...and two more for a PACTOR-1 or P2 return turn, which takes two
exchanges: the break-in that takes the link, then the QRT packet. Counted from
the break-in reaching the air, so one repeat on each leg still ends in a QRT."""

QRT_TURN_TICKS = 4
"""Time for a P1/P2 sender to follow its changeover with an ordinary packet."""

GOODBYE_PLACE_TICKS = GOODBYE_CYCLES * LONG_TICKS
"""Base-raster ticks allowed to place the first terminal packet: 15 seconds.

Starts at a terminal disconnect request, independently of packet retries and
peer traffic. A refused emission spends no retry, but cannot lease the link
indefinitely. Once a goodbye keys, GOODBYE_CYCLES owns its answer timeout.
"""

GOODBYE_ID_TICKS = 3 * LONG_TICKS
"""One CW ID can cover two answers and cost a third while the peer requests a repeat."""


UNREAD_RUNG_REPEATS = 16
"""Held codewords one PACTOR-3 data packet may draw, after an entry packet was
keyed and before any ordinary field of the new waveform has been acknowledged,
before the link retreats to PACTOR-1. A CS5 does not count: SCS's MAXErr resets
on request controls, and a CS5 is the IRS commanding the repeat.

A REPEAT TRAIN AGAINST AN UNREAD RUNG CANNOT END ON ITS OWN. `_on_nak`'s budget
is right to forgive a repeat request -- the reverse channel is working -- but
pactor3.md §7 reads the same codeword from the other side: "a station that
answers a peer with the same codeword every cycle is telling it, correctly, to
send the same packet forever". A peer that read the entry packet and has never
taken one packet of the rung behind it is doing exactly that, and the ISS has no
protocol remedy: the level is the IRS's to command (CS5), and a held CS1
commands nothing. KB5LZK, 2026-09-11, twenty-seven keyings of one field.

SIXTEEN, AND IT IS TWICE THE SILENCE BUDGET. The two counts measure different
failures of the same cycle -- `ArqConfig.max_retries` a cycle the peer did not
answer, this one a cycle it answered by asking again -- and a fade that takes
out the forward path alone runs the second without the first, so a bound at the
silence budget would cut an 80 m night path that is merely slow. A first data
packet is also the one worth the most patience: the peer has to acquire the rung
on it, which is close to the same allowance `on_cycle` already gives the entry
packet (`ENTRY_GRANT_CYCLES` requests while `entry_pending`), spent twice over.

AND IT IS NOT A VERDICT. Exhaustion falls back WITHOUT ruling PACTOR-3 out
(`ptc.PtcHost.fall_back`), because fourteen or sixteen cycles of a fade is not
evidence about what a station can decode -- so the link can climb again, and the
peer's next grant is taken. A gear command resets it: a peer working the ladder
is a peer doing its job, not a peer stuck.

UNDER `--no-p3-fallback` THE BOUND ENDS THE LINK INSTEAD. There is no lower rung
to retreat to once that door is closed, and repeating past the bound spends
carrier on a packet the peer has refused 17 times. So the bound says what
it is doing and QRTs in PACTOR-3 (`_give_up`), which is the same ending every
other budget in this module has. WHAT A REFERENCE ISS DOES WHEN THE IRS HOLDS ITS
CODEWORD IS ON NO TAPE WE HAVE -- neither reference session contains a held
codeword at all -- so this is a local policy, not a reading of one.
"""


RECLAIM_CODEWORDS = 3
"""Codewords decoded from the peer while THIS station also holds the receiving
role, before the IRS takes the link back.

BOTH ENDS RECEIVING WAS A FAULT WITH NO EXIT. `_take_link` was unreachable from
a stranded IRS -- the only ways out were the hold budget and the QRT -- so the
strand was signed off rather than ended. KB5LZK, 2026-08-28: from TX[19],
sixteen consecutive cycles of this station sending nothing but 120 ms
acknowledgements while the far end sent no data at all, `rx CS REQ` standing in
the host log through the whole of it.

WHAT AUTHORISES IT IS WHAT THE PEER SENT, NOT THIS END'S COUNTER, which is the
correction `_on_nak` already carries and this is its mirror. An IRS owes the ISS
one control signal a cycle and sends no packets, so a bare codeword from the
station we are receiving from is that station holding the receiving role --
`on_rx_cs` reads it as exactly that and then had nothing to do with it. A retry
count says nothing about the far end and a changeover is a statement about the
far end.

CS3 IS NOT ONE OF THEM and keeps its own reading: it is the head of the peer's
changeover packet, so the peer is the sending station and there is no strand at
all. It resets this count where it resets the silence budget.

Three, and consecutive. One codeword is a fade artefact or a word out of
somebody else's link that landed in our window; two could be a single answer
repeated; three running, with no data packet between them, is a station that
held the receiving role across the whole span. Deliberately below
`ArqConfig.max_retries`, as `UPGRADE_SILENCE_CYCLES` is: the reclaim is spent
before the give-up, so a strand ends by taking the link rather than by hanging
up.
"""


# --------------------------------------------------------------------------- #
# Connect operators -- what a host's `C` argument asks for
# --------------------------------------------------------------------------- #

CONNECT_PREFIXES = {"%": "robust", "!": "longpath", ";": "longpath"}
"""The SCS connect operators a `C` argument may carry [PTC-IIIusb 4.1 §6.22].

`C %DL6MAA` asks for a Robust Connect and `C !DL6MAA` -- or `;DL6MAA` -- for a
longpath call, and the manual says so of the host interface too: "this is also
valid for WA8DED hostmode". The two are EXCLUSIVE, because a robust call is
"only allowed within the normal PACTOR time frame" and never on the longpath
cycle, so the PTC refuses `C !%CALL` and `C %!CALL` rather than choosing one.
"""

CONTYPE_ACCEPTS = {
    0: (),
    1: ("normal", "longpath"),
    2: ("robust",),
    3: ("normal", "longpath", "robust"),
}
"""Which incoming calls each `CONType` answers [PTC-IIIusb 4.1 §6.22.1].

0 takes no connect at all; 1 only "the usual PACTOR-I connects", which is the
one FSK connect frame under either of its call types; 2 only robust calls; 3,
the default, all of them.
"""

def answers_call(contype: int, variant: str) -> bool:
    """Whether an on-air station configured with `contype` answers `variant`."""
    return variant.lower() in CONTYPE_ACCEPTS[contype]


def parse_connect_arg(arg: str) -> tuple[str, str]:
    """Split a `C` argument into its callsign and the call it asks for."""
    call, variant = arg.strip(), "normal"
    while call[:1] in CONNECT_PREFIXES:
        if variant != "normal":
            raise ValueError("a connect takes one operator, % or !")
        variant, call = CONNECT_PREFIXES[call[0]], call[1:]
    if not call:
        raise ValueError("connect needs a callsign")
    return call.upper(), variant


class State(StrEnum):
    """The link states, shared verbatim with the other modems in the flock.

    A StrEnum rather than a bare class of constants: it still compares equal to
    its own string, so `state == "CONNECTED"` and every f-string keep working,
    but a typo is now an AttributeError instead of a silently false comparison,
    and the set is enumerable. These five names are byte-identical across three
    independent FSMs, which is the one part of the ARQ layer that genuinely is
    common -- the state machines around them are not.
    """

    DISCONNECTED = "DISCONNECTED"
    LISTENING = "LISTENING"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    DISCONNECTING = "DISCONNECTING"


@dataclass
class ArqConfig:
    # Cycle grid (pactor3.md / spec.py). One data packet per cycle.
    cycle_s: float = spec.CYCLE_SHORT_S            # 1.25 s [spec]
    data_cycle_s: float = spec.CYCLE_LONG_S        # 3.75 s [spec]
    max_retries: int = 8                           # [ours — spec gap]
    max_connect_retries: int = 6                   # [ours]
    """Cycles with no sign of the peer before a connect attempt is abandoned.

    THE BUDGET HAS TO OUTLAST THE EVIDENCE RULE. `onair._ConnectEvidence` needs
    three accepts at one turnaround before it will call a codeword a station, and
    a real gateway supplies them sparsely: WS8EOC answered `onair-0730-2036` on
    cycles 3, 5 and 7. A cycle the peer was heard in buys one back
    (`note_peer_heard`), but it is charged first and forgiven at the NEXT tick,
    so reaching cycle 7 costs five. At four this aborted the session one cycle
    before the rule could close it -- measured, not reasoned. Six leaves a cycle
    of margin, and it is what `tools/lib/attempts.sh` passes on the pactor
    attempt.
    """
    # Speed adaptation over the 6 published speed levels, and it is the RECEIVING
    # station that drives it: M.1798 §4 gives CS4 ("increase to the next higher
    # speed level") and CS5 ("repetition and a reduction to the next lower level")
    # and gives the sending station no gear command at all. So this threshold is
    # spent at the IRS, which is the end that has the evidence -- it is the one
    # decoding. [spec 4 gives the levels and the commands; the threshold is ours]
    speed_up_after: int = 3                        # [ours — "several" clean cycles]
    # WHY: stock reference facts (12-12) section 5.5 / P3EFF-1217 K4MSU and Kiwi:
    # two loaded good DATA packets qualify P3; P2 has its separate cadence.
    p3_speed_up_after: int = 2
    p3_max_try: int = 2  # SCS MAXTry: total emitted attempts at the trial speed, 1..9.
    p3_established_stall_repeats: int = 6
    """Legacy bound for ambiguous repeated gear commands, not a data-repeat
    descent threshold. Established data waits for the IRS's CS5 (MAXDown)."""
    p3_maxdown_hold: str = "held"
    p3_max_down: int = 5  # SCS MAXDown: consecutive receive errors before CS5, 2..30.
    p3_breakin_tries: int = 3
    """Unanswered changeover keyings before the turn goes back to the peer
    (`_resume_unread_turn`); 0 keys the changeover until the link ends."""
    p3_handback_limit: int = 2
    """Consecutive unread changeover bursts, on one peer counter with no
    acknowledged changeover between them, before the link ends on a QRT
    instead of another hand-back; 0 hands back for as long as the peer keys.
    WS8EOC 40 m 2026-11-16 21:57Z repeated one 0x41 invite under eight
    bursts of ours and read none of the 24 keyings. Of every changeover
    answered on 11-14 and 11-16, none needed a second hand-back first."""
    p3_breakin_cs5: str = "accept"
    """"accept": a CS5 to our P3 changeover acknowledges it and the turn opens
    at SL5 with counter 1, as the stock ISSs of PIII_Complete_1 do (unknowns.py
    CHANGEOVER_ANSWER_CS5); "repeat" keys the changeover again."""
    p3_counter_gap: str = "accept"
    """"accept": a PACTOR-3 counter one past the expected one is held for one
    repeat request, then taken with the expected packet logged lost; at once
    when it invites the changeover. "hold" holds it for as long as it comes."""
    p3_resumed_silence: str = "unread"
    """"unread": a stint `_resume_unread_turn` hands back is ended by
    `max_retries` silent cycles until the peer is heard again, once the peer
    asked for the changeover again or was read repeating its counter after an
    earlier hand-back; "budget" only after the request; "lifetime" leaves
    every such stint to the 120 s CRC-free lifetime, like any P3 receive stint,
    and so does a first hand-back the peer never answered at all: WS8EOC on
    80 m, 2026-09-13 21:43 CDT (captures/onair-0913-2143), went on keying
    packets for twelve cycles after our unread changeover. WS8EOC on 40 m,
    2026-11-16 21:57Z, went silent after its eighth hand-back on one counter
    and took eighteen ACKs into nothing before the operator ended it."""
    p3_handback_silence: str = "resume"
    """A first hand-back the peer neither asked about nor answered, then
    `p3_breakin_tries` receive windows with no decode and no packet structure:
    "resume" takes the changeover as read and keys our next packet as the ISS;
    "qrt" ends the stint on the `max_retries` silence budget; "lifetime" leaves
    it to the 120 s CRC-free lifetime. WS8EOC 40 m 2026-11-16 22:28:57Z
    answered our changeover TX[57] with CS1 at 0 bit errors 139 ms past its
    end, under our read window's close, and repeated that CS1 every cycle to
    the end of the tape while we ACKed its old counter: both ends receiving.
    A window nobody checked for structure is not counted, so 0913-2143's cede,
    keyed as packets we could not read, keeps the lifetime. "resume" also
    needs an answer slot behind the changeover to have stood occupied, as
    11-16's did behind TX[58]: WS8EOC 80 m 2026-11-25 01:45Z left all three
    of ours empty, was taken as having read the changeover, and answered each
    of our 34 counter-1 packets with CS1 or nothing until our QRT."""
    p3_speed_policy: str = "current"
    """"current" is the flown ladder; "stock" is the SCS manual's ISS as the
    Dragons were measured to run it (P3-SPEED-CYCLE-POLICY-0922): a CS4 climbs
    only when the queue exceeds the field, every CS4 acknowledges, MAXTry is 1, and a repeated CS6 is held P3_CS6_HOLD_REPEATS times."""
    p3_cs6_restore: bool = False
    p3_repeated_cs4: str = "repeat"
    p3_unread_after_gear: str = "parity"
    p3_unread_after_cs6: str = "repeat"
    """"repeat": an unread copy behind our keyed CS6 is answered CS6 again. A
    gateway that honoured the CS6 takes any CS1/CS2 after it as the ACK of the
    packet in flight: K4MSU 22:00, W6IDS 05:06, WM4RB 06:48, WD1O 07:09 and
    KB3PCY 08:58 on 2026-11-16/17 each answered par(N) to an unread first
    packet in the new cycle length and next read counter N+2, the greeting short
    by that packet. A gateway that missed the CS6 reads the repeat as ACK and
    toggle, which is what the first one asked. "parity" answers par(N), as the
    Dragons' IRS did in five episodes recorded 2026-09-20 to 09-23, each
    repeating par(N) 8 to 10 times while our counter never advanced."""
    p3_entry_candidate_cycles: int = 3
    """Entries a P3 entry may still key once a first answer head is heard and
    awaits its corroborating cycle; 0 leaves the retry budget as it was. KC0TPS
    30 m 2026-11-16 23:04Z drew its only CS1 to the ninth entry and WM4RB 40 m
    22:47Z its only CS3 to the tenth, each held as a candidate, and the budget
    sent QRT on the next cycle."""
    p3_soft_combine: bool = True
    """Recover a long-cycle SL2/SL3 field that fails alone from the summed
    projected cells of its held copies (`p3rx.ProjectedMemory`). Off leaves
    only the header-anchored `p3rx.FieldMemory`."""
    p3_repeat_bound: bool = True
    """Legacy configuration compatibility; no longer closes on repeats."""
    p3_cs4_parity: bool = False
    """Hold a first CS4 on an even counter as a repeat (default off).
    Below the top level, a CS4 that follows another word acknowledges either
    counter parity and requests a speed-up. A CS4 that follows a CS4, and any
    CS4 over a speed trial, is a repeat request whatever this flag says: the
    trial goes out again at its level without spending MAXTry and is never
    credited on that word. With this flag on, an even counter also holds
    `P3_CS4_PARITY_REPEATS` first CS4s, then takes the next as ACK. Entry, break-in and first-of-stint packets remain exempt;
    the top-level CS4 policy is separate."""
    p3_unkeyed_answer: str = "parity"
    """"parity": a CS1/CS2 on a cycle whose packet we never keyed names the
    counter the peer awaits, so it acknowledges nothing; when that counter is
    the even-counter speed-up trial a CS4 answered, the trial was not read
    and goes out again at the level it climbed from. Such a trial's bytes
    settle once the packet behind it is answered. K4MSU 40 m 2026-11-16
    22:42Z: CS4 to SL2 counter 0, then CS2 twice on cycles we missed, and the
    counter was never keyed again. "ack" credits the word to the unkeyed
    packet, as before."""
    p3_mail_cs4_confirm: bool = True
    p3_mail_cs4_wait_ticks: int = 96
    p3_mail_cs4_breakin: str = "yield"
    """What the peer taking the link does to the mail CS4 wait. "yield" handles
    its CS3 or changeover packet as every other break-in is handled: the
    retained field is settled by it, we become the IRS and read the peer.
    "hold" keeps the field unvalidated, stops
    keying and lets the wait run out as transfer unconfirmed. No flag: the
    modem's parser surface is frozen (tools/consolelib/test_parser_surface.py)."""
    speed_up: str = "auto"                         # [ours — "auto" or "hold"]
    """Whether this station may ask the peer for a rung at all.

    "hold" suppresses our requests for the peer to transmit faster; it does
    not suppress received speed commands. It exists because the original count
    above was blind to how the cycles it spanned actually went.
    MEASURED, WS8EOC 80 m 2026-09-13 21:35, off the arm's own cycle ledger:
    `speed_up_after` closed on three accepted packets spread over
    seventeen cycles, twelve of which read nothing, and the CS4 it drew took a
    link delivering the greeting at 38% legibility to 3% -- 1 read cycle of 35,
    against a witness that proves the gateway transmitted in every one of them
    and repeated the same SL2 block 33 times. The consecutive-cycle rule in
    `_gear_cs` is the fix for that arm; this is the arm-level override for a
    path already known to be marginal, and it binds BOTH gear seams, the
    stalled-run exit of `repeat_gear` included -- a CS4 keyed to break a stall
    is still a rung the peer climbs.
    """
    repeat_gear: int = 0                           # [ours — off by default]
    """Identical repeats answered identically before the IRS asks for a gear.

    THE COUNT ABOVE NEVER REACHES A LINK THAT IS NOT MOVING. `speed_up_after`
    spends ACCEPTED traffic packets, and a repeat is not one -- so a peer that
    repeats forever produces no clean run, the link never leaves the level it
    stalled on, and the one control word that asks a stalled link to change
    anything is never keyed.

    MEASURED, WS8EOC 2026-09-13, off the arm's own cycle ledger. The arm that
    stalled read `SL1 status=0x21 seq=1` on thirty-six consecutive
    cycles, answered every one of them CS2 -- the alternation word for an odd
    counter, and the same word the two arms that delivered the whole greeting
    keyed against the same byte -- and the gateway advanced on none of them. It
    is the only arm on file whose transmit log holds no CS4 at all.

    So this counts ANSWERS rather than acceptances: N identical packets answered
    with one identical codeword, and the next repeat gets CS4 instead. "CS4 and
    CS6 substitute in that slot" (pactor3.md 7) -- the request acknowledges the
    counter it replaces, so the alternation is not broken and the counter law is
    untouched. Off by default: it substitutes a codeword on a link that today
    keys the reference's own answer, and no arm has flown it.

    NOT THE LONG CYCLE, which is the other thing the repeated packet asks for.
    Every longest repeat run in all three ledgered arms sits on a bit-5 packet
    (x12, x16, x36), but granting that ask at SL1 is what `_answer_cs` refuses
    above, for the reason 0911 measured: the ladder has no long frame there, so
    our raster goes long while the peer stays on its short comb.
    """
    min_sl: int = 1
    max_sl: int = 6
    entry_sl: int = 3
    """The speed level the PACTOR-3 phase of a link OPENS at.

    Not `min_sl`. An UNINVITED upgrade has to be acquirable from a standing start
    by a peer with no reason to be expecting one, and our own monitor reads levels
    1 and 2 only through a wider level first -- level 1's header block is the
    variable header alone and level 2 carries four of the sixteen constant
    headers.

    A GRANTED upgrade is a different question and has its own answer,
    `ptc.GRANT_ENTRY_SL`: a peer that sent `0x59A` is waiting for the entry
    packet, and the entry packet both references key is level 1 on tones 5 and 12
    -- the pair every level shares, which is what makes it acquirable off a
    PACTOR-1 raster. "Levels 1 and 2 cannot be acquired cold" was a property of
    the monitor and not of the protocol; the real IRS acquired that burst cold and
    answered it.

    MEASURED, twice and independently. A real off-air PACTOR-1 -> PACTOR-3 session
    (the PACTOR-3 reference capture, DL6MAA) opens its PACTOR-3 phase at
    speed level 3 and climbs 3 -> 4 -> 5 -> 6 across the session, on the raster its
    PACTOR-1 connect answer set. And an independent monitor acquires level 3 from
    a standing start on every run, while it reads levels 1 and 2 only through a
    wider one -- `tests/shrike/test_p3_oracle.py:NARROW_LEVELS_NOTE`."""
    traffic_sl: int | None = None
    """Optional experimental speed override after a PACTOR-3 entry answer.

    By default retain the acquired level: SL1 after a grant, or `entry_sl`
    after an uninvited upgrade. An ordinary ACK proves acquisition at that
    level, not permission to climb. CS4 commands the next level relative to
    the transmitted entry and takes precedence even over an explicit override.
    """
    entry_ladder: tuple[str, ...] = ("template",)
    """The entry packets a granted upgrade keys, in order.

    Repeated grants advance an optional rung after `UPGRADE_SILENCE_CYCLES`
    requests. The final rung gets `ENTRY_GRANT_CYCLES` requests; silence has its own
    consecutive-cycle limit. Refusals have a separate local placement budget.

    A LADDER BECAUSE THE PEER OFFERS THE CYCLES. Four gateways across three bands
    granted the upgrade and then repeated `0x59A` thirteen to seventeen times
    apiece while this station keyed four packets and fell back -- so the rungs
    below cost nothing that was not already on the table, and the grant is the
    only place the alternatives can be tried at all.

    `template` is the shape pactor3.md §17.1 records: an empty field, so `spec.TEMPLATE`
    fills it, at the data type the reference declares, unswapped. `burst` is the
    same packet behind `placement`'s acquisition preamble, for a receiver that
    turns out to need one. `data` is the shape this station keyed through the
    2026-08-26 slot -- user text at type 0 -- kept nameable so an arm can put the
    control back on the air rather than reason about it.

    ONE RUNG BY DEFAULT, and it is the one that was measured clear at both ends:
    `template` took four of the four cycles available to it. `burst` is grounded
    outright in `ENTRY_RUNGS_GROUNDED` -- it keys one slot in two, and a rung
    offered on half the cadence of the one it is compared against is not
    comparable to it. That was prose in this docstring while the field it
    documents armed the rung by default, so it is a refusal now:
    `check_entry_ladder` will not build a ladder holding it, and the arithmetic
    is in the message.

    `data` can be selected and is not in the default ladder: no gateway has
    taken it, so it costs cycles an alternative could have.

    `p2sl1` is a PACTOR-2 speed-level-1 short frame in the entry's slot: two
    100 Bd DPSK carriers at 1400 and 1600 Hz, the tones the peer's PACTOR-1
    tracker is already following, unswapped, an empty field at the same fill as
    the PACTOR-3 template. In the August 31 entry experiment, the
    general P2-bridge reading was retired on the independent monitor, but every
    gateway that grants us and never takes the entry is a P4dragon, and both
    completions on tape are against PTC-II class peers -- so
    this is the one-variable candidate against `template` as control.

    `p4chirp` is not a PACTOR-3 packet at all: it is PACTOR-4 speed level 1's
    two-tone chirp entry (`p4chirp`), for the possibility seven sessions never
    examined -- that a gateway rostered "Pactor 3,4" grants at ITS maximum, and
    the level §17.1's "the answering station commands the change" commands was
    only ever read off stations whose maximum was PACTOR-3. It renders 3307.5 ms
    into a 1.25 s cycle, so it keys one slot in THREE -- which is not `burst`'s
    grounding arithmetic in a longer coat: PACTOR-4 chirp mode's own cycle is
    3.75 s, exactly three of these slots, and the 442.5 ms left before that
    boundary clears the 210 ms listen floor that grounds `burst`. What it costs
    instead is the peer's two intervening answer slots, transmitted over -- the
    price of asking a 3.75 s question on a 1.25 s raster, and the ask itself."""

    long_cycle: bool = True
    """Whether this station will take the link onto the 3.75 s cycle.

    OFF IS A REFUSAL THIS STATION CAN MAKE AND THE PROTOCOL CANNOT SAY. Neither
    end commands the length alone: the ISS suggests with status bit 5 and the IRS
    commands with CS6, so declining is simply never raising the bit and answering
    a peer's raised one with the ordinary gear codeword -- which is what the
    reference IRS does when it holds a request for a cycle (DL6MAA's bit-5 drop
    at 47.87 s is answered CS1, and the CS6 comes one packet later).

    A CS6 THAT ARRIVES ANYWAY IS STILL FOLLOWED. There is no codeword meaning
    "I cannot", and a station that holds the short raster through a CS6
    desynchronises the session -- so this governs what we ASK for and what we
    GRANT, and never what we do with a command already on the air.
    """

    contype: int = 3
    """Which incoming calls this station answers -- SCS `CONType` and its own
    default [PTC-IIIusb 4.1 §6.22.1]. The table is `CONTYPE_ACCEPTS`."""

    conintegrity: int = 0
    """SCS `CONIntegrity`: search for robust calls with less error tolerance,
    which costs "roughly 2 dB" of the SNR the search reaches down to (P4dragon
    firmware 2.40). It takes the listening search's robust-image tolerance from
    15 bit errors to 6 (`p1rx.search_calls`).
    """

    host_error_limit: int | None = None
    """SCS MAXError threshold, when explicitly selected by a host.

    None preserves the existing driver/bench air-error budgets. Host selection
    controls unanswered calls and consecutive air errors; it does not enlarge
    independent transmit-refusal, entry-campaign or capture-lifetime bounds.
    Stock value 255 disables this air-error timeout, not those local bounds.
    """

    def __post_init__(self) -> None:
        check_entry_ladder(self.entry_ladder)
        if (self.host_error_limit is not None and
                (not isinstance(self.host_error_limit, int)
                 or not 30 <= self.host_error_limit <= 255)):
            raise ValueError('host_error_limit must be 30..255 or None')
        if (not isinstance(self.p3_mail_cs4_wait_ticks, int)
                or isinstance(self.p3_mail_cs4_wait_ticks, bool)
                or self.p3_mail_cs4_wait_ticks < 1):
            raise ValueError("p3_mail_cs4_wait_ticks must be a positive integer")
        if not 1 <= self.p3_max_try <= 9:
            raise ValueError("p3_max_try must be 1..9")
        if (not isinstance(self.p3_established_stall_repeats, int)
                or isinstance(self.p3_established_stall_repeats, bool)
                or self.p3_established_stall_repeats < 1):
            raise ValueError("p3_established_stall_repeats must be a positive integer")
        if self.p3_maxdown_hold not in ("held", "once"):
            raise ValueError("p3_maxdown_hold is held or once, "
                             f"not {self.p3_maxdown_hold!r}")
        if not 2 <= self.p3_max_down <= 30:
            raise ValueError("p3_max_down must be 2..30")
        if self.p3_breakin_tries < 0:
            raise ValueError("p3_breakin_tries must be 0 or more")
        if self.p3_handback_limit < 0:
            raise ValueError("p3_handback_limit must be 0 or more")
        if self.p3_breakin_cs5 not in ("accept", "repeat"):
            raise ValueError("p3_breakin_cs5 is accept or repeat, "
                             f"not {self.p3_breakin_cs5!r}")
        if self.p3_counter_gap not in ("accept", "hold"):
            raise ValueError("p3_counter_gap is accept or hold, "
                             f"not {self.p3_counter_gap!r}")
        if self.p3_resumed_silence not in ("unread", "budget", "lifetime"):
            raise ValueError("p3_resumed_silence is unread, budget or lifetime, "
                             f"not {self.p3_resumed_silence!r}")
        if self.p3_handback_silence not in ("resume", "qrt", "lifetime"):
            raise ValueError("p3_handback_silence is resume, qrt or lifetime, "
                             f"not {self.p3_handback_silence!r}")
        if self.p3_mail_cs4_breakin not in ("yield", "hold"):
            raise ValueError("p3_mail_cs4_breakin is yield or hold, "
                             f"not {self.p3_mail_cs4_breakin!r}")
        if self.p3_unread_after_gear not in ("parity", "repeat"):
            raise ValueError("p3_unread_after_gear is parity or repeat, "
                             f"not {self.p3_unread_after_gear!r}")
        if self.p3_entry_candidate_cycles < 0:
            raise ValueError("p3_entry_candidate_cycles must be 0 or more, "
                             f"not {self.p3_entry_candidate_cycles!r}")
        if self.p3_unread_after_cs6 not in ("repeat", "parity"):
            raise ValueError("p3_unread_after_cs6 is repeat or parity, "
                             f"not {self.p3_unread_after_cs6!r}")
        if self.p3_repeated_cs4 not in ("repeat", "ack"):
            raise ValueError(f"p3_repeated_cs4 is repeat or ack, not {self.p3_repeated_cs4!r}")
        if self.p3_speed_policy not in ("current", "stock"):
            raise ValueError(f"p3_speed_policy is current or stock, not {self.p3_speed_policy!r}")
        if self.contype not in CONTYPE_ACCEPTS:
            raise ValueError(f"contype is 0..3, not {self.contype!r}")
        if self.conintegrity not in (0, 1):
            raise ValueError(f"conintegrity is 0 or 1, not {self.conintegrity!r}")


#: What `ArqIO.send_packet` returns for a burst the seam declined to key.
#:
#: Distinct from `None`, which is a seam that does not measure what it rendered,
#: and from a byte count, which is a seam that keyed. A guard that drops a burst
#: takes no air, so the cycle it would have spent is not a retry: on 2026-09-03
#: the ACK guard and the QRM guard dropped one changeover packet each and both
#: were charged, so the strand ended two cycles before it had spent that much
#: air -- the arm's transmit numbering jumps TX[14] to TX[17] with nothing keyed
#: between them.
REFUSED = -1
# A control withheld because the link lacks a usable transmit path.
UNKEYED = -2


class ArqIO:
    """Sink the FSM drives. A real modem implements this over the PHY + host."""

    breakin_rides_a_packet = True
    """Whether taking the link keys a CS3-headed PACKET or the bare codeword.

    True for PACTOR-1 and PACTOR-3, where a changeover packet is a codeword head
    and a shortened field behind it; a seam that says nothing keeps that. False
    where the protocol has no such frame -- `ptc.PtcHost` answers it per link,
    and PACTOR-2 is the case. See `on_cycle`."""

    asking_for_a_grant = False
    """Whether a grant is the only way this link reaches PACTOR-3.

    `ptc.PtcHost` answers it per link, and only for the arm the grant is the
    whole ask of -- not for every PACTOR-1 packet whose status byte carries the
    default announcement. A seam that says nothing keeps today's behaviour."""

    p3_qrt_confirm = False
    """Opt in to the captured P3 terminal-marker experiment after a QRT ACK."""

    p3_tx_gear_hold = False
    """Trial: repeated P3 gear commands retain the unacknowledged packet."""

    @property
    def uninvited_entry(self) -> bool:
        return False

    def connect_burst(self, mycall: str, dxcall: str) -> None: ...   # P1 FSK connect
    # ...and it answers with the payload bytes it actually RENDERED, `REFUSED`
    # for a burst it declined to key, or None for a seam that does not measure.
    # `PactorArq._sent` reads it: a renderer handed a field it cannot carry
    # truncates in silence -- `placement.link_packet` cut a 276-byte long-cycle
    # field to the short path's 59 and the ARQ settled all 276 -- and the FSM is
    # the only layer that can tell the two lengths apart.
    def send_packet(self, sl: int, payload: bytes, status: int,
                    breakin: bool = False) -> Optional[int]: ...  # P3 data pkt
    def send_cs(self, cs_index: int) -> Optional[int]: ...  # REFUSED, UNKEYED, or accepted
    def send_p3_terminal(self, header_bit: int) -> Optional[int]:
        """Emit the short SL1 terminal marker; REFUSED if not keyed."""
        return REFUSED
    def send_p1_cs(self, index: int) -> None: ...                    # 12-bit PACTOR-1 CS
    def upgrade(self, payload_waiting: bool) -> bool: ...   # leave PACTOR-1; did we?
    def fall_back(self, why: str, *,
                  rule_out: bool = True) -> Optional[bool]:
        """Apply fallback; False retains the protocol and its pending upgrade."""
    def fail_down_entry(self) -> Optional[bool]:
        """Leave an entry three keyed copies did not confirm; False keeps keying it."""
        return False

    def breakin_now(self) -> None: ...                # a changeover packet next
    def connected(self, mycall: str, dxcall: str) -> None: ...
    def disconnected(self) -> None: ...
    def defer_rx_close(self) -> bool:
        """Whether the peer's final ACK is queued until the driver keys it."""
        return False
    def deliver(self, blob: bytes) -> None: ...                      # -> host data port
    def supervisor(self, code: str, params: bytes) -> None:
        """A function block off the peer's character stream, not host data."""
        self.log(f"supervisor: {code} {params.decode('cp437')}".rstrip())
    def acknowledged(self, n: int) -> None:
        """The link's `n`th packet of ours was acknowledged, before the next
        one is cut: what the host queues here rides it."""
    def buffer(self, nbytes: int) -> None: ...
    def payload_confirmed(self, blob: bytes) -> None:
        """Original host bytes settled by a peer, excluding protocol traffic."""
    def wire_confirmed(self, n: int) -> None:
        """RF telemetry includes protocol traffic, in character-stream units."""
    def contact_ready(self) -> bool:
        return True
    def begin_scan_hold(self) -> bool:
        """Acquire the producer's scan hold on this same session owner."""
        return True
    def end_scan_hold(self) -> None:
        """Release a previously acquired producer hold."""
    def dial_cipher(self, mycall: str, dxcall: str) -> None:
        """Start the payload cipher of an outgoing call; ValueError refuses it."""

    def log(self, msg: str) -> None: ...


@dataclass
class _Packet:
    status: int
    payload: bytes
    sl: int
    retries: int = 0
    repeats: int = 0
    copies: int = 0                     # repeat requests at the current gear
    stall_repeats: int = 0              # qualified CS1/CS2 replies at this level
    cs4_repeats: int = 0                # CS4s held as repeats
    unanswered: int = 0                 # keyings in a row the peer did not answer
    heard: bool = False                 # an answer began, unread, behind a keying
    breakin: bool = False
    entry: bool = False
    uninvited: bool = False             # the uninvited upgrade's first P3 packet
    p1_keyed: KeyedBlock | None = None
    sent_sl: Optional[int] = None
    sent_at_level: int = 0
    trial_from: Optional[int] = None
    cs5_opening: bool = False           # counter 1 of a turn a CS5 opened
    candidate_extended: bool = False
    idle_trial: bool = False
    offered: bool = False
    repeat_requested: bool = False
    unsettled_by: Optional[int] = None
    delivery_uncertain: bool = False
    cs5_recut: bool = False            # explicit descent of an ordinary field
    cs6_tail_from: Optional[int] = None  # original field's level during tail recovery
    cs6_tail_attempts: int = 0
    cs6_tail_echoes: int = 0            # consecutive CS6s over the short retries
    cs6_tail_bytes: Optional[int] = None  # shortest recovery copy actually emitted
    empty_turn_recovery: bool = False  # retain turn policy through unread fallback
    p3_request: int | None = None       # request bit of the last emitted copy
    p3_ack: int | None = None           # history-selected ACK for that copy
    either_ack: bool = False            # an entry keyed on the reversed phase: CS1 and CS2 both take it

    @property
    def seq(self) -> int:
        return self.status & spec.STATUS_SEQ


@dataclass
class _ReceiveOpportunity:
    token: int
    generation: int = 0
    peer_window: bool = False
    qualified: bool = False
    presence_checked: bool = False
    presence_settled: bool = False
    presence_source: str = 'unsupported'
    elapsed_ticks: int = 0
    silence_pending: bool = False
    crc: bool = False
    data_crc: bool = True
    crc_peer: bool = True
    irs_data: bool = True
    peer_control: bool = False
    silence_before_crc: int | None = None
    occupied: bool = False
    carrier: bool = False
    gear_error_counted: bool = False
    host_error_counted: bool = False
    # Full current packet interval supplied by the driver, without local holes.
    # This is input availability, not occupancy, CRC or peer-presence credit.
    recovery_available: bool = False
    cycle_ticks: int = 1
    packet_phase: float | None = None
    crc_phase: float | None = None
    current_crc: bool | None = None
    crc_level: int | None = None
    current_crc_level: int | None = None
    plain_ack: int | None = None
    late_ack: bool = False
    gear_settled: bool = False
    traffic: bool = False
    traffic_phase: float | None = None


@dataclass
class _P3ClimbRequest:
    origin: int
    counter: int
    opportunity: int
    remaining: int
    opening: bool = False
    emitted: bool = True
    phase: float | None = None


@dataclass
class _P3WireTrial:
    saved: int
    counter: int
    acquisition: _P3ClimbRequest
    failures: int = 0
    settled: int = -1
    reply: int | None = None
    failure_recorded: bool = False
    direct_data: bool = False
    direct_settled: bool = False
    reply_emitted: bool = False
    failed_opportunity: int | None = None
    rejected: bool = False

    @property
    def opportunity(self):
        return self.acquisition.opportunity

    @property
    def phase(self):
        return self.acquisition.phase

    @property
    def origin(self):
        return self.acquisition.origin

    @property
    def blocks_new_trial(self):
        return not self.reply_emitted or self.failure_recorded


@dataclass
class _LentField:
    """A late field already on the host port under a counter our keyed word
    sent back, so the peer re-cuts it from the same stream position."""
    seq: int
    field: tuple[int, bytes]
    chars: bytes
    span: int          # host characters past that position once it was handed up


@dataclass
class _P3DownRequest:
    origin: int
    target: int
    counter: int
    opportunity: int
    word: int = CS_NAK
    failed_at: int = 0
    cycle_pending: bool = False


@dataclass
class _P3Reception:
    token: int
    phase: float | None
    crc: bool
    traffic: bool = False
    subcycle: int = 0
    level: int | None = None


@dataclass
class _P3IrsAdaptation:
    request: _P3ClimbRequest | None = None
    wire_trial: _P3WireTrial | None = None
    ordinary_word: int | None = None
    ack_phase: int = 0
    # Only CS5 leaves the alternation in doubt. Negative holds the alternate word.
    ack_run: int | None = None
    down: _P3DownRequest | None = None
    receptions: list[_P3Reception] = field(default_factory=list)
    failures_before_history: int = 0
    qualified_level: int = 1
    qualified_run: int = 0
    opening_level: int | None = None
    opening_failures: int = 0
    opening_failure_start: int = 0
    expected_level: int | None = None
    unconfirmed_target: bool = False
    clean_after: int = 0
    last_request: tuple | None = None
    last_failed_request: _P3ClimbRequest | None = None


class PactorArq:
    """Cycle-locked stop-and-wait ARQ for PACTOR-3 (one packet per cycle)."""

    def __init__(self, io: ArqIO, cfg: Optional[ArqConfig] = None):
        self.io = io
        self.cfg = cfg or ArqConfig()
        self.state = State.DISCONNECTED
        self.role: Optional[str] = None            # ISS (sending) | IRS (receiving)
        # Which end of the call this station sits at, which `role` does not say:
        # ISS and IRS swap at every changeover and this does not swap at all.
        # PACTOR-1's read instant is asymmetric in exactly this and nothing else
        # -- see `tests.shrike.test_ackplace`.
        self.answering = False
        self.mycall = self.dxcall = ""
        self._listen = False
        self._scan_hold = False

        # Sending side
        self.p4_admitted = False
        self.p4_expected = False
        self.p4_heard = []
        self.p4_sf8_eligible = None
        self._p4_lent = b""
        self.withdrawing = False                   # P4 still has a loan to give back
        self._outbuf = bytearray()                 # host byte stream awaiting TX
        self.payload_ledger = PayloadLedger()
        self.cipher: cipher.LinkCipher | None = None
        self._link_generation = 0
        self._p1_silent_cycles = 0
        self._p1_decoded_cycle = False
        self.tx_queued_bytes = self.tx_acked_bytes = self.tx_retired_setup_bytes = 0
        self._p3_tx_epoch = 0
        self._p3_tx_phase = 0                     # header request phase XOR counter parity
        self._p3_ack_next: int | None = None      # plain ACK armed by control history
        self._p3_ack_after_cs6 = False             # either CS1 or CS2 answers the packet after CS6
        self._entry_grants = 0
        self._entry_form_left = 0                  # grants until the entry's request bit reverses
        self._entry_form_from = 0                  # copies keyed when it last did
        self._p3_cs5_count = 0                    # CS5s in the unacknowledged episode
        self._p3_changeover_id = None
        self._p3_app_failed = False
        self._next_seq = 0
        self._inflight: Optional[_Packet] = None
        self._mail_cs4_candidate: _Packet | None = None
        self._mail_cs4_wait: int | None = None
        self._mail_cs4_ceded = False
        self._mail_cs4_answers = 0
        self.transfer_unconfirmed: dict | None = None
        self.unconfirmed_transfers: list[dict] = []
        self._entry_p1_current = False
        self._entry_on_grant = False
        self._entry_close_limit = 0
        self._p3_entry_confirmed = False
        self._entry_p1_close = False
        self._entry_local_close = False
        self._p3_tx_gear_command: int | None = None
        self._cs6_held = 0
        self._sl = self.cfg.min_sl
        self._established_sl = self._peer_sl = self._sl
        self._ladder = P3_LADDER
        self._clean_run = 0
        self._p3_irs = _P3IrsAdaptation()
        self._p3_irs_suspended = None
        self._p3_rx_errors = 0
        self._p3_rx_sl: int | None = None
        self._p3_climb_from: int | None = None
        self._p3_climb_tried = False
        self._p3_unread_started = 0
        self._p3_unread_down_sent = False
        self._p3_cs4_backoff_sl: int | None = None
        self._p3_cs4_failures = 0
        # The ISS follows received CS6. The IRS separates the observed peer
        # cycle from its requested target and actual command emission.
        self._cycle_long = False
        self._cycle_request: bool | None = None
        self._cycle_command_emitted = False
        self._cs6_wait = 0
        self._subtick = 0                          # driver ticks into a long cycle
        self._buffer_raw = 0
        self._tail_released = False                # see `_release_cs6_tail`
        self._connect_retries = 0
        self._host_sync_packets = 0
        self._host_air_errors = 0
        self.robust_answer: Optional[int] = None   # see on_rx_robust_answer
        self._refused_burst = False                # see REFUSED and `_sent`
        self._peer_heard = False
        self.peer_reads = 0                        # frames decoded from the peer
        self._peer_asked_for_channel = False
        self._peer_wants_us_sending = False
        self._p3_data_turn_grant = False
        self._p3_empty_turn_grant: int | None = None
        self._peer_frame_cycle = False             # a peer packet read while ISS
        self._peer_raster_burst = False            # ...or a burst on its own comb
        self._peer_receiving = 0                   # see RECLAIM_CODEWORDS
        self.caller_unread = False                 # answered, no caller packet yet

        # Receiving side
        self._expected_seq = 0
        self.p1_receive = ReceiveTurn()
        self._rx_seen = False                      # anything fed under this counter
        self._rx_ahead = 0                         # host characters past the peer's cut
        self._rx_lent: _LentField | None = None    # handed up under a refused counter
        self._rx_unplaced = False                  # the peer's cut can no longer be found
        self._rx_accepted = 0                      # packets taken, never reset
        self._repeat_answer: tuple[int, ...] | None = None  # see cfg.repeat_gear
        self._repeat_run = 0
        self._repeat_pending: tuple[tuple[int, ...], int] | None = None
        self._last_rx_field: tuple[int, bytes] | None = None
        self._last_rx_chars: bytes | None = None
        self._last_rx_decoder = None
        self._last_p1_rx_chars: bytes | None = None
        self._rx_decoder = compress.Decoder()      # wire coding -> host characters
        self._rx_si = compress.Supervisor()        # ...and characters -> host bytes
        self.acked = 0                             # our packets acknowledged, this link

        # Turnaround intents
        self._over_pending = False                 # hand over once the buffer drains
        self._over_offered = False                 # a P3 over's bit 6 has gone out
        self._idle_trial_spent = False             # this turn's one idle CS4 trial
        self._idle_trial_offer = False             # ...whose packet raises bit 6 again
        self._p3_next_trial_from: Optional[int] = None
        self._p3_cs5_opening = False
        self._p3_open_fallback: Optional[int] = None
        self._p3_cs4_last = False                  # the IRS's last word this turn was CS4
        self._p3_unsettled: Optional[_Packet] = None
        self._cs6_restored: Optional[_Packet] = None
        self._breakin_pending = False              # take the link at the next cycle
        self._breakin_armed = False                # ...but only behind a good packet
        self._breakin_packet = None                # that packet's level and status
        self._breakin_invited = False              # pended by the peer's bit 6 alone
        self._empty_turn_laps = self._empty_turn_position = 0
        self._empty_turn_seq = self._empty_turn_grant_position = None
        self._empty_turn_pending = self._empty_turn_spent = False
        self._empty_take_spent = False
        self._held_invitations = 0                 # new empty bit-6 packets in a row
        self._empty_turn_warned = False
        self._empty_turn_last_result = None
        self._empty_turn_stall_reason = None
        self._empty_turn_active = None
        self._turn_ack_owed = False
        self._turn_ack_pending = False
        self._turn_head_wait = self._turn_ack_cycle = False
        self._stint_tail = False                   # a packet may still be in the air
        self._qrt_pending = False                  # terminate once the buffer drains
        self._qrt_turn_wait = 0
        self._qrt_turn_acked = None
        self._qrt_turn_head = self._qrt_reclaim = False
        self._qrt_keyed: _Packet | None = None
        self._p3_non_qrt_seq: int | None = None  # last counter keyed without QRT this turn
        self._goodbye_over: _Packet | None = None  # keyed idle the QRT may replace
        self._qrt_peer_packet = self._qrt_peer_acked = None
        self._rx_close_pending = False             # peer QRT still owes an ACK
        self.close_watch = None
        self._rx_close_cycles = self._rx_close_subtick = 0
        self._recovering = False                   # yielded after a silent peer
        # Survives the teardown on purpose -- `_finish_disconnected` clears the
        # intents, and the caller reads this afterwards to say what the ending
        # was. Reset where the next link begins instead.
        self.said_goodbye = self.goodbye_acked = self.peer_closed = False
        # A P1 or P2 return turn needs two exchanges: the break-in
        # that takes the link, then the QRT packet (`_next_packet`).
        self.goodbye_breaks_in = False
        self.terminal_confirm_started = False
        self._goodbye_cycles = self._goodbye_subtick = 0
        self._peer_packet_cycle = False            # the peer's CRC-valid packet, this cycle
        self._rx_held = False                      # ...and one held back for a gap
        self._gap_requested: Optional[int] = None  # the gap counter asked for again
        self.counters_lost = 0
        self._terminal_confirm_pending = self._terminal_confirm_emitted = False
        self._terminal_confirm_ticks = 0
        self._terminal_confirm_seq = self._terminal_header = 1
        self._disconnect_ticks: int | None = None
        self._disconnect_id_ticks: int | None = None
        self._budget_goodbye = False
        self.goodbye_unplaceable = False
        self._silent_cycles = 0
        self._resumed_unread = False
        self._handbacks = 0                        # unread bursts on one peer counter
        self._handback_changeover: Optional[_Packet] = None
        self._handback_quiet = 0
        #: Our PACTOR-3 packets on this link: transmissions, and packets acknowledged.
        self.p3_keyed = self.p3_taken = 0
        self._dark_windows = 0
        self._p3_crc_wait_ticks = 0
        self._refused_cycles = 0                   # ...and cycles WE could not key
        self.missed_slots = 0
        self._rx_this_cycle = False
        self._burst_at_anchor = False              # ...where an answer is due
        self._receive_opportunity: _ReceiveOpportunity | None = None
        self._receive_opportunity_serial = 0
        self._unrepaired = 0                       # packets that arrived unreadable
        # Cycles since an upgrade the peer has not answered, or None when there
        # is no unconfirmed upgrade outstanding. Cycles rather than seconds
        # because on this link the cycle IS the clock (UPGRADE_SILENCE_CYCLES).
        self._unanswered_upgrade: Optional[int] = None
        # Grant provenance is separate from entry_pending, which also selects
        # the special P3 entry renderer. Native P2 uses ordinary SL1 packets.
        self._upgrade_granted = False
        # ...and the other way the same window can end: cycles the peer spent
        # asking for the entry packet again. See `note_upgrade_unread`.
        self._upgrade_asked = False
        self._upgrade_reply_owed = False
        self._upgrade_owned_grant = False
        self._upgrade_requests = 0
        self._entry_partial_requests = 0
        self._entry_partial_owned = False
        self._entry_reply_credits = {}
        self._upgrade_refusals = 0
        self._entry_window_truncated = False
        self._entry_truncated_windows = 0
        self._entry_quiet_cycles = self._entry_undecoded = 0
        self._entry_activity = self._entry_window_observed = False
        self._entry_p1_word, self._entry_p1_words = False, 0
        # Consecutive cycles whose only answer was an unassigned word, and a
        # flag the present cycle sets. `note_upgrade_unread` credits the retry
        # budget only while the run is inside `ENTRY_GRANT_CYCLES`.
        self._grant_run = 0
        self._granted_cycle = False
        # ...and what the channel carried in those cycles. See
        # `note_burst`.
        self._upgrade_bursts: list[float] = []
        # ...and the cycles that carried something no reader here could shape.
        # See `note_unreadable_answer`.
        self._unreadable_answers = 0
        self._entry_rung = 0
        # An entry packet has been keyed and nothing ordinary has been
        # acknowledged since. It is what arms `UNREAD_RUNG_REPEATS`, and it is
        # armed by the KEYING rather than by the upgrade: an uninvited upgrade
        # keys no entry packet, so it has no entry to exempt and the bound
        # would spend itself on a link nobody asked for the waveform on.
        self._entry_keyed = False

    # -- helpers ----------------------------------------------------------
    def _to(self, s: str) -> None:
        if s != self.state:
            self.io.log(f"state {self.state} -> {s}")
            self.state = s

    @property
    def ladder(self) -> Ladder:
        """The speed levels of the protocol this link is in (`LADDERS`)."""
        return self._ladder

    @ladder.setter
    def ladder(self, ladder: Ladder) -> None:
        """Written by the seam that changes the link's protocol, as `cycle_long`
        is. The level comes down with it where the new ladder is shorter, because
        a rung that does not exist chunks to nothing the renderer can build."""
        self._ladder = ladder
        self._sl = min(self._sl, self._top)

    @property
    def _top(self) -> int:
        """The highest rung this link may climb to: the ladder's, or the
        config's where that is lower."""
        return min(self.cfg.max_sl, self._ladder.top)

    @property
    def _climb_top(self) -> int:
        """The highest rung our CS4 may ask for on the cycle the link is on.

        SL4 ON A PACTOR-3 LONG CYCLE, because that is as far as the receiver
        reads a long packet in front of its own answer (`sl1_packet_at`,
        `sl2_packet_at`, `_p3_long_level_prekey`). A level above it would decode
        only behind the key and be answered with the cycle before's word: the
        failed speed-up every long-cycle CS4 on file drew before the long SL2
        read existed.
        """
        if self._cycle_long and self._ladder is not P2_LADDER:
            return min(self._top, 4)
        return self._top

    @property
    def entry_level(self) -> int:
        """The level a phase of this link's own protocol opens at.

        `ArqConfig.entry_sl` is PACTOR-3's, and so is its reason; a ladder that
        does not share it names its own (`P2_LADDER`).
        """
        opens = self._ladder.entry_sl
        return min(self.cfg.entry_sl if opens is None else opens, self._top)

    @property
    def traffic_level(self) -> int:
        """Retain the acquired level unless an entry experiment overrides it."""
        level = self._sl if self.cfg.traffic_sl is None else self.cfg.traffic_sl
        return min(level, self._top)

    @property
    def speed_level(self) -> int:
        """Current speed level, 1..`ladder.top`."""
        return self._sl

    @speed_level.setter
    def speed_level(self, sl: int) -> None:
        """Set by the seam that knows the link changed protocol under us.

        A PACTOR-1 link has no speed level, so the one this holds while the link
        is in PACTOR-1 is stale, and the level a PACTOR-3 phase opens at is not
        `min_sl` -- see `ArqConfig.entry_sl` and `entry_level`.
        """
        self._sl = min(self._top, max(self.cfg.min_sl, sl))
        self._peer_sl = self._sl
        self._established_sl = self.cfg.min_sl
        # Entry bookkeeping sets the level after the CS4 that answered entry.
        cs4_last = self._p3_cs4_last
        self._reset_p3_trial()
        self._p3_cs4_last = cs4_last
        # WHY: P3-GEAR-1217 section 4: a nominal gear write is not a
        # completed DATA decode or a new receive turn; it forgives no failures.
        if self._inflight is not None:
            self._inflight.trial_from = None

    @property
    def cycle_long(self) -> bool:
        """Whether the link is on the 3.75 s cycle (spec.CYCLE_LONG_S).

        The ISS follows received CS6; the IRS follows the peer's observed
        frame header. A requested or emitted CS6 is separate transition state,
        not proof that the peer has changed. The renderer reads this to pick
        geometry (`placement.LONG_PATHS`) and the driver may read it for the
        raster; the seam that changes the link's protocol writes it, because a
        PACTOR-1 link has no long cycle for it to be true of.
        """
        return self._cycle_long

    @cycle_long.setter
    def cycle_long(self, long: bool) -> None:
        self._cycle_long = bool(long)
        self._subtick = 0
        self._cycle_request = None
        self._cycle_command_emitted = False

    @property
    def slot_s(self) -> float:
        """One base slot of this link's raster; a long cycle is `LONG_TICKS` of them.

        The connect variant decides it, at both ends: a longpath call stretches
        the grid to 1.4 s [PT-III §3], which is all SCS's modem changes on the
        longpath marker (13440 samples at 9600 Hz instead of 12000).
        """
        return (spec.CYCLE_SHORT_LONGPATH_S if self.connect_variant == "longpath"
                else self.cfg.cycle_s)

    @property
    def cycle_s(self) -> float:
        """One turn of the link in seconds, at its current length."""
        if not self._cycle_long:
            return self.slot_s
        return (spec.CYCLE_LONG_LONGPATH_S if self.connect_variant == "longpath"
                else self.cfg.data_cycle_s)

    @property
    def cycle_request(self) -> bool | None:
        """The IRS's requested target, pending observation of that peer cycle."""
        return self._cycle_request

    @property
    def cycle_command_emitted(self) -> bool:
        """Whether the outstanding CS6 actually keyed since the last peer frame.

        The receiver can use this to cover the possible new-length packet while
        keeping the observed cycle distinct. It is not permission to transmit
        into that packet: the normal placement and occupancy guards still apply.
        """
        return self._cycle_command_emitted

    def observe_peer_cycle(self, long: bool) -> None:
        """Reconcile a CRC-valid ordinary IRS packet's physical cycle header.

        An old-cycle repeat ends the wait for the previous command, restoring
        that cycle's reply opportunity. Answer selection acknowledges a repeated
        packet normally instead of renewing CS6; a new packet may negotiate
        again. A matching header confirms the transition.
        """
        if self.role != IRS or self.state not in (State.CONNECTED, State.DISCONNECTING):
            return
        self._cycle_long = bool(long)
        self._subtick = 0
        self._cycle_command_emitted = False
        if self._cycle_request == self._cycle_long:
            self._cycle_request = None

    @property
    def rx_progress(self) -> int:
        """How many packets this station has ACCEPTED, and nothing else -- a
        duplicate leaves it where it was, and so do a failed CRC and a sequence
        gap, both of which are answered with a NAK rather than an
        acknowledgement. It counts deliveries, so a stint's worth of it is what
        a byte stream can be graded against.

        NOT THE ALTERNATION, which every level reads off `rx_seq` instead. This
        one is free-running and the numbering an acknowledgement answers is not:
        a changeover restarts the counter and leaves this where it was, so a
        codeword keyed off it lands on whichever face the link happens to have
        reached. PACTOR-1's did, and on 2026-09-02 it came up CS2 -- the repeat
        request -- and VE1YZ sent the same seven bytes 45 times.
        """
        return self._rx_accepted

    @property
    def rx_seq(self) -> int:
        """The mod-4 counter of the last packet ACCEPTED from the peer.

        EVERY LEVEL'S ALTERNATION IS A FUNCTION OF THIS: the codeword answering
        a packet is CS1 for an even counter and CS2 for an odd one
        (`ptc.PtcHost._counter_cs_for`, and `_p1_cs_for` through it), so what it
        has to follow is the number in the peer's own status byte -- which
        restarts at every changeover, along with the sequence it numbers.

        Before anything has been accepted it reads one BELOW the counter this end
        expects, which is the useful answer rather than a placeholder: the
        codeword it produces is the one that does not acknowledge the packet the
        link is waiting for, and an IRS still owes a codeword in the cycles
        before it has read anything. The two seeds differ because the two
        numberings do -- a link counts from one and a changeover from zero -- so
        a called station holds CS1, the connect answer, and a station that has
        just yielded holds CS2, which is the request for the changeover packet.
        """
        return (self._expected_seq - 1) % SEQ_MOD

    @property
    def tx_seq(self) -> Optional[int]:
        """The mod-4 counter of the packet awaiting acknowledgement, or None.

        This identifies the pending payload. P3's separate `p3_tx_ack` identifies
        its ordinary acknowledgement from the control-exchange history.
        """
        if self._terminal_confirm_pending:
            return self._terminal_confirm_seq
        return None if self._inflight is None else self._inflight.seq

    def p3_tx_request(self, status: int) -> int:
        """ISS header request bit, independent of the plain ACK after CS5.

        The counter survives a descent; the request alternation need not.
        Preview renders use their own status with the same turn phase.
        """
        return (status & 1) ^ self._p3_tx_phase

    def p3_ack_after_cs6(self, word: int) -> bool:
        """Take CS1 or CS2 `word` as the ACK of the packet after the peer's CS6.

        WHY: after its CS6 a stock IRS asks again with CS6 and answers the next
        packet CS1 whatever the counter (VE3KPG-40 12-18 15:51Z: CS1 on seq=3
        behind CS6 on seq=2, then on all fifteen duplicates, no CS5); a stock
        ISS takes either word there (VE3KPG-80 0924-0010 and VE1YZ-40
        0921-0539 took CS2 on 3 behind our CS6 on 2). The word heard sets the
        alternation from here.
        """
        packet = self._inflight
        if (not self._p3_ack_after_cs6 or self.role != ISS or packet is None
                or packet.sent_sl is None or self._terminal_confirm_pending
                or getattr(self.io, "protocol", None) != spec.Protocol.PACTOR3):
            return False
        packet.p3_ack = self._p3_ack_next = word
        self.io.log(f"P3 CS{word + 1} after a gear word acknowledges seq={packet.seq}")
        return True

    def p3_entry_ack(self, word: int) -> bool:
        """Take CS1 or CS2 `word` as the ACK of an entry keyed on the reversed phase.

        A peer that has not read the entry answers `0x59A`, so either P3 word
        says it has. The word heard sets the alternation from here.
        """
        packet = self._inflight
        if packet is None or not packet.either_ack or self.role != ISS:
            return False
        packet.p3_ack = self._p3_ack_next = word
        return True

    @property
    def p3_ack_phase(self) -> int:
        """1 when the IRS's CS1/CS2 alternation runs against counter parity."""
        return self._p3_irs.ack_phase

    @property
    def p3_copy_ack(self) -> int | None:
        op = self._receive_opportunity
        if op is not None and op.crc_peer and op.current_crc is (not op.late_ack):
            return op.plain_ack
        return None

    @property
    def p3_tx_ack(self) -> Optional[int]:
        """CS index for the emitted copy; a refused render cannot move it."""
        if self._inflight is None:
            return None
        if self._inflight.p3_ack is not None:
            return self._inflight.p3_ack
        bit = self._inflight.p3_request
        return self.p3_tx_request(self._inflight.status) if bit is None else bit

    @property
    def terminal_confirm_pending(self) -> bool:
        """The opted-in P3 QRT marker still needs emission or its answer."""
        return self._terminal_confirm_pending

    @property
    def terminal_confirm_emitted(self) -> bool:
        """At least one terminal marker reached the transmit seam successfully."""
        return self._terminal_confirm_emitted

    @property
    def answering_grant(self) -> bool:
        """An unconfirmed PACTOR-3 entry standing on the peer's PACTOR-1 grant.

        An entry taken off a Robust Connect answer or its bridge is not one: no
        grant train asks for it again, and it keeps its own silence rule.
        """
        return (self._entry_on_grant and self.entry_pending
                and (not self.terminal_pending or self._entry_close_limit > 0)
                and getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR3)

    @property
    def standing_on_grant(self) -> bool:
        """An unconfirmed entry on a PACTOR-1 grant, in the mode it granted.

        The granting station reads that mode only and grants until its own time
        limit, so the entry stands as long as it does."""
        # A local P2 close still needs the entry to drain text and key QRT.
        return self.answering_grant or self._entry_on_grant and self.p2_entry_pending

    @property
    def upgrade_unanswered(self) -> bool:
        """The link changed protocol and nothing has been heard in the new one.

        The window UPGRADE_SILENCE_CYCLES is counted over, and it is public
        because `ptc.PtcHost` has to tell a PACTOR-1 frame that is a verdict on
        the upgrade from one that is older than the upgrade itself.
        """
        return self._unanswered_upgrade is not None

    @property
    def p2_entry_pending(self) -> bool:
        """Native P2 grant awaiting confirmation, independent of P3 rendering."""
        return self._upgrade_granted and self._ladder is P2_LADDER

    payload_bytes_override: int | None = None
    """Field size for a link that is not PACTOR-3. A PACTOR-1 packet carries 8
    bytes at 100 Bd and 20 at 200; the PACTOR-3 speed-level table says 5 at SL1,
    so an un-upgraded link chopped its own callsign announcement to `1W9SS`."""

    breakin_bytes_override: int | None = None
    """...and what is left of that field once the CS3 head has taken its share: 7
    bytes at 100 Bd, 18 at 200. It is a second number and not a derivation because
    the head is 2 bytes at one rate and 3 at the other. Chunking a break-in packet
    at the full field size silently drops the overflow -- the renderer truncates."""

    entry_pending: bool = False
    """The upgrade was granted and the entry packet has not been answered yet.

    Set and cleared by `ptc.PtcHost`, which owns the grant; read here and by the
    renderer, because each has half of what an entry packet is. THE FIELD IS THE
    HALF THAT LIVES HERE: the entry packet carries `spec.TEMPLATE` and no user
    data, so `_start_next_packet` holds the buffer back while this stands.

    MEASURED, and it is the whole of what a working entry packet has ever been
    seen to be. DL6MAA's -- the only one in recorded history that a peer read --
    is `0f 8f 87 c7 c3 1a 66 89`: the template, a status byte at data type 6, the
    CRC. This station keyed `39 53 53 4a 20 02 74 f8` instead, five bytes of user
    text at type 0, and four gateways across three bands answered every one of
    them with the `0x59A` they had granted with. That word says the peer is
    asking again; §7 says it is what a receiver repeats both when nothing arrived
    AND when it will not take what did, so the air cannot tell the two apart.
    What the air can say is that no independent receiver has ever accepted a
    type-0 entry packet cold, and that a peer which has just granted knows every
    one of the 81 symbols it is waiting for -- against which a wrong field is not
    a degraded entry packet but a different one."""

    @property
    def entry_variant(self) -> str:
        """Which rung of `cfg.entry_ladder` this grant is standing on."""
        return self.cfg.entry_ladder[min(self._entry_rung,
                                         len(self.cfg.entry_ladder) - 1)]

    @property
    def _stock(self) -> bool:
        return (self.cfg.p3_speed_policy == "stock"
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3)

    @property
    def p3_max_try(self) -> int:
        return 1 if self._stock else self.cfg.p3_max_try

    @property
    def air_error_limit(self) -> int:
        return (self.cfg.max_retries if self.cfg.host_error_limit is None
                else self.cfg.host_error_limit)

    def _charge_host_air_error(self) -> bool:
        """Count one failed opportunity, across silence, CRC and role changes."""
        if self.cfg.host_error_limit in (None, 255):
            return False
        opportunity = self._receive_opportunity
        if opportunity is None or not opportunity.host_error_counted:
            self._host_air_errors += 1
            if opportunity is not None:
                opportunity.host_error_counted = True
        return self._host_air_errors >= self.cfg.host_error_limit

    def _payload_bytes(self, breakin: bool = False, *, level: int | None = None,
                       long: bool | None = None) -> int:
        if breakin and self.breakin_bytes_override:
            return self.breakin_bytes_override
        if self.payload_bytes_override:
            return self.payload_bytes_override
        # Field sizes follow the negotiated cycle and the active protocol.
        return self._ladder.payload(self._sl if level is None else level,
                                    self._cycle_long if long is None else long)

    # ==================================================================== #
    # Host-driven events
    # ==================================================================== #
    @_owner_operation
    def on_host_listen(self, on: bool) -> None:
        self._listen = on
        if self._scan_hold:
            return
        if on and self.state == State.DISCONNECTED:
            self._to(State.LISTENING)
        elif not on and self.state == State.LISTENING:
            self._to(State.DISCONNECTED)

    @property
    def scan_held(self) -> bool:
        return self._scan_hold

    def acquire_scan_hold(self) -> bool:
        """One owner operation: test admission, hold the producer, inhibit calls.

        A driver must serialize this with receive acquisition and transmission.
        The logical engine cannot acquire a physical station lease by itself.
        """
        if self.state not in (State.DISCONNECTED, State.LISTENING):
            return False
        if self._scan_hold:
            return True
        if (self._outbuf or self._inflight is not None or not self.io.contact_ready()
                or not self.io.begin_scan_hold()):
            return False
        self._scan_hold = True
        if self.state is State.LISTENING:
            self._to(State.DISCONNECTED)
        return True

    def release_scan_hold(self) -> None:
        if not self._scan_hold:
            return
        self.io.end_scan_hold()
        self._scan_hold = False
        if self._listen and self.state is State.DISCONNECTED:
            self._to(State.LISTENING)

    connect_variant: str = "normal"
    """Which call `io.connect_burst` keys: a value of `CONNECT_PREFIXES`.

    Read by the keying seam as it renders, the way `entry_variant` is, so the
    host's connect operator reaches the waveform without every layer between
    carrying it -- and so the calls a retry resends are the call the host asked
    for rather than the default."""

    connect_fallback_after: Optional[int] = None
    """How many unanswered robust calls buy the rest of the retries in normal.

    A robust call is a different waveform, not a louder one, and a station whose
    `CONType` is 1 answers none of them [PTC-IIIusb 4.1 §6.22.1]. Counted in the
    same place the budget is -- a cycle the peer was heard in spends no retry and
    buys no fallback either -- and the variant is read at the render, so the
    remaining calls go out normal without the link restarting."""

    entry_watch = None
    """An outgoing chat call can ask to close an entry the peer keeps granting."""

    rx_listener = None
    """Called with a record of each packet the peer's field reached us in,
    decoded: an attended console shows what arrives before a record is whole.
    A packet we already had is marked `repeat` and carries no text."""

    rx_position = staticmethod(lambda: None)
    """The card index the receiver has read to, for `rx_listener`'s records."""

    rx_card_index = staticmethod(lambda sample: sample)
    """The card index of a sample on the PACTOR-4 link's own timeline."""

    last_connect: Optional[tuple[str, str]] = None
    """Callsign and operator of the last connect THIS station initiated.

    A bare `C` re-dials it as it was dialled: the PTC re-inserts the `%` when
    the last link this end initiated was a Robust Connect, and the longpath `!`
    persists the same way [PTC-IIIusb 4.1 §6.22.2]. Kept apart from `dxcall`,
    which a station calling US overwrites."""

    @_owner_operation
    def on_host_connect(self, mycall: str, dxcall: str) -> None:
        """Call a station, `dxcall` carrying any SCS connect operator.

        An empty `dxcall` is the PTC's bare `C`: re-dial the last remote, with
        the operator it was called with.
        """
        if self._scan_hold:
            raise ValueError("SCANNER HOLD ACTIVE")
        if self.state not in (State.DISCONNECTED, State.LISTENING):
            raise ValueError("CHANNEL CONTACT ACTIVE")
        if dxcall.strip():
            dxcall, variant = parse_connect_arg(dxcall)
        elif self.last_connect is not None:
            dxcall, variant = self.last_connect
        else:
            raise ValueError("no station has been called yet")
        if self.transfer_unconfirmed is not None:
            # History owns the finalized prior record. A new unanswered call
            # must not update it from the old ledger's now-retired spans.
            self.transfer_unconfirmed = None
            self.payload_ledger = PayloadLedger()
        self.io.dial_cipher(mycall.upper(), dxcall)
        self.mycall, self.dxcall = mycall.upper(), dxcall
        self.connect_variant = variant
        self.last_connect = (dxcall, variant)
        self.role, self.answering = ISS, False
        self._to(State.CONNECTING)
        self._connect_retries = 0
        self._host_sync_packets = 1
        self._peer_heard = False
        self.robust_answer = None
        self.io.connect_burst(self.mycall, self.dxcall)     # P1 FSK connect [spec]
        self.io.log(f"connect burst -> {self.dxcall}"
                    + ("" if variant == "normal" else f" ({variant} call)"))

    @_owner_operation
    def on_host_data(self, blob: bytes, *, before_qrt: bool = False) -> bool:
        """Queue host data. Accepted in either role: an IRS holds it until it
        becomes the ISS, which is how a host can write ahead of a changeover.

        `before_qrt` is a PTC client's `D`: text it writes before the QRT is
        built is still text in the transmit buffer, sent first [PTC-IIIusb 4.1
        6.37], and ptc-go writes its queued `D` ahead of the data it queued
        before it. Building the QRT leaves CONNECTED, which ends that.

        OTHERWISE NOT ONCE THE GOODBYE IS OWED. The QRT follows the packet that
        drains the buffer, so a host still writing keeps postponing it -- and on
        the paths that end a link this end has given up on, the far end is not
        going to deliver those bytes anyway. Accepting a write during teardown
        would hold the goodbye off indefinitely.

        BOTH ARE LOGGED. Both refusals lose host bytes for good -- the B2F
        layer answers a proposal block with one line and has no resend -- and
        the only symptom either produces is a stage that stops advancing.
        `UNREPAIRED_BUDGET` reaches here from inside the receive that hands
        those very bytes up, so the drop can be one call away from the delivery
        that caused it. The count and the reason, never the bytes: what a host
        wrote is its own business, and `;PR:` carries the login.

        WHAT GOES IN THE BUFFER IS A CHARACTER STREAM, not the host's bytes.
        Every level below this one drops 0x1E and reads 0x1C as the opening of a
        supervisor block -- PACTOR-1 by the 1990 description and MEASURED
        against SCS's own monitor at every field position, PACTOR-3 because
        `placement.field_info` pads a part-filled field with IDLE and every
        receive path takes it back off (`spec.field_payload`). So `transparent`
        runs at the top of the stack and `_rx_si` undoes it at the top of the
        other one, and the level the link is at never comes into it. A B2F body
        is lzhuf output, near enough uniform that each value turns up about once
        in every 256 bytes of it.

        The escape is what `_buffer_raw` counts, because it is what has to be
        transmitted before the goodbye can ride out: `_on_ack` subtracts the
        field it sent, which is these bytes and not the host's.
        """
        if self._entry_p1_close and self.cipher is not None:
            self.io.log(f"{len(blob)} bytes from the host discarded -- the link is closing")
            return False
        if self._entry_p1_close:
            # Preserve rejected in-process application writes as modem history,
            # as before. They are not admitted host payload and earn no credit.
            # PtcHost rejects external writes before calling this branch.
            self._queue(compress.transparent(blob))
            return False
        if self.state != State.CONNECTED or self._qrt_pending and not before_qrt:
            self.io.log(f"{len(blob)} bytes from the host discarded -- "
                        + ("the goodbye is owed" if self._qrt_pending
                           else f"the link is {self.state}"))
            return False
        if self._goodbye_over is not None and self._inflight is None:
            # Text behind the `D` must not take the keyed packet's counter
            # either: that packet goes back in flight and the text follows it.
            self._inflight, self._goodbye_over = self._goodbye_over, None
            self._next_seq += 1
        if self.cipher is not None:
            if self.cipher.error is not None:
                self.io.log(f"{len(blob)} bytes from the host discarded -- "
                            "the encrypted link is ending")
                return False
            if not self.cipher.settled:
                self.payload_ledger.accept(bytes(blob))
                self.io.buffer(self._buffer_raw)
                return True
        self._queue(compress.transparent(blob), original=blob)
        return True

    def take_waiting(self) -> None:
        """The link's encryption is known: queue what the host wrote before."""
        while self.payload_ledger.waiting:
            text = self.payload_ledger.waiting.popleft()
            self._queue(compress.transparent(text), original=text, waited=True)

    def drop_waiting(self) -> None:
        if held := sum(map(len, self.payload_ledger.waiting)):
            self.io.log(f"{held} bytes waiting for the link's encryption were not sent")
        self.payload_ledger.withdraw()

    def queue_protocol_data(self, blob: bytes) -> None:
        """Callsign announcements are not writes from the external host."""
        self._queue(compress.transparent(blob))

    @_owner_operation
    def on_host_supervisor(self, block: bytes) -> None:
        """Queue a supervisor block as written: `compress.supervisor_block`
        has made it a character stream already, and `transparent` would make it
        text."""
        if self._entry_p1_close:
            self._queue(block)
            return
        if self.state != State.CONNECTED or self._qrt_pending:
            self.io.log(f"supervisor block {block!r} discarded -- the link is "
                        f"{self.state}")
            return
        self._queue(block)

    @_owner_operation
    def on_rx_p4(self, reg):
        """Record P4 evidence and keep the link alive; no legacy ARQ action."""
        from .p4observation import Registered, Kind
        obs = reg.observation
        if (obs.kind == Kind.LONG and obs.frame is not None and not obs.late_decode
                and self.p4_sf8_eligible is not None
                and not self.p4_sf8_eligible(obs)):
            obs = replace(obs, frame=None, provisional=True)
            reg = replace(reg, observation=obs)
        if reg.outcome in (Registered.EXPIRED, Registered.DUPLICATE):
            return reg
        if not (obs.kind == Kind.LONG and obs.provisional and not obs.placed):
            self.note_peer_heard()
        self.p4_expected = True
        if obs.provisional:
            return reg
        if self.rx_listener is not None:
            self._tell_rx(p4=obs, began=self.rx_card_index(obs.stream_sample))
        if reg.outcome == Registered.EXTENDED:
            for i, old in enumerate(self.p4_heard):
                if old.kind == Kind.WORD and abs(old.stream_sample-obs.stream_sample)<obs.fs//10:
                    self.p4_heard[i] = obs
                    return reg
        if not any(old.kind == obs.kind and abs(old.stream_sample-obs.stream_sample)<obs.fs//10
                   for old in self.p4_heard):
            self.p4_heard.append(obs)
        return reg

    @_owner_operation
    def on_p4_link_down(self, *, closed: bool) -> None:
        """The PACTOR-4 driver's link is over; `closed` when the peer took our close."""
        self.goodbye_acked = closed
        self._finish_disconnected()

    def lend_bytes(self, n: int, *, held: bytes = b"") -> bytes:
        """Lend a transparent field to P4 without changing legacy ARQ state."""
        if n < 1:
            raise ValueError("field capacity must be positive")
        if self._p4_lent != held:
            raise RuntimeError("P4 already holds unacknowledged bytes")
        stop = min(n, len(self._outbuf))
        # Walk escape pairs: an escaped SB is a complete pair, not an opener.
        i = 0
        while i < stop:
            width = 2 if self._outbuf[i] == compress.SB else 1
            if i + width > stop:
                stop = i
                break
            i += width
        field = bytes(self._outbuf[:stop])
        self._p4_lent = held + field
        del self._outbuf[:stop]
        self.io.buffer(self._buffer_raw)
        return field

    @property
    def keyed_bytes(self) -> int:
        """Bytes of the packet on the air or waiting for its answer, for any thread to read."""
        packet = self._inflight
        return len(self._p4_lent) or (len(packet.payload) if packet is not None and packet.sent_at_level else 0)

    def settle_bytes(self, wire: bytes, *, remaining: bytes = b"") -> None:
        """Publish only an accepted P4 packet's acknowledged byte count."""
        if wire + remaining != self._p4_lent:
            raise ValueError("settlement does not match P4's lent packet")
        if wire:
            # A link that a phase jump took to PACTOR-4 still has packet 1 in
            # flight. The jump may yet fall back to PACTOR-1; an acknowledged
            # PACTOR-4 packet proves the peer read packet 1, which heads the ledger.
            self._settle_inflight()
        self._p4_lent = remaining
        self._buffer_raw -= len(wire)
        self.tx_acked_bytes += len(wire)
        self.io.wire_confirmed(len(wire))
        self.io.payload_confirmed(self.payload_ledger.settle(len(wire)))
        self.io.buffer(self._buffer_raw)

    def return_bytes(self, wire: bytes, *, held: bytes = b"") -> None:
        """Return an unacknowledged P4 packet ahead of later host writes."""
        if held + wire != self._p4_lent:
            raise ValueError("return does not match P4's lent packet")
        self._outbuf[:0] = wire
        self._p4_lent = held
        self.io.buffer(self._buffer_raw)

    def _queue(self, wire: bytes, *, original: bytes | None = None,
               waited: bool = False) -> None:
        if wire:
            self._reset_empty_turn_recovery(queued=True)
            self._empty_take_spent = False
        self._over_offered = self.withdrawing = False
        self.tx_queued_bytes += len(wire)
        if self._p3_app_failed:
            self.transfer_unconfirmed['suffix'] += wire
        elif self._entry_p1_close:
            # A host writing while terminal QRT runs cannot create P1 traffic.
            self.transfer_unconfirmed['suffix'] += wire
        else:
            self._outbuf += wire
        self._buffer_raw += len(wire)
        self.payload_ledger.queue(wire, original, waited=waited)
        self.io.buffer(self._buffer_raw)

    def clear_unsent(self) -> None:
        """CLr: preserve fields already offered, including a split escape.

        Inflight semantics beyond this unsent-only policy require stock traces.
        Retirement never calls the peer-confirmation callback.
        """
        self.payload_ledger.withdraw()
        offered = len(self._inflight.payload) if self._inflight else 0
        offered += len(self._p4_lent)
        start = self.payload_ledger.boundary_after(offered)
        preserve = start - offered
        removed = len(self._outbuf) - preserve
        self.payload_ledger.discard(start, self.payload_ledger.wire_pending)
        del self._outbuf[preserve:]
        self._buffer_raw -= removed
        self.io.buffer(self._buffer_raw)

    def drop_withheld(self) -> None:
        """Take back a packet that never went out, and everything behind it."""
        self.requeue_inflight()
        self.clear_unsent()
        self._refused_burst = False

    def clear_unconfirmed(self) -> None:
        """Clear a receiving station's queue: the packet a changeover left
        unconfirmed goes with it, since nothing of it may be sent again."""
        if self.role == IRS and not self._p4_lent:
            self.requeue_inflight()
        self.clear_unsent()
        if self.role == IRS and not self._outbuf and not self._qrt_pending and not self._breakin_armed:
            # Asked for to send those bytes: taken with none, it cuts the peer off.
            self._breakin_pending = self._breakin_invited = False

    @_owner_operation
    def on_host_withdraw(self) -> None:
        """Nothing queued has a use any more. PACTOR-4's loan is its turn
        machine's to give back, at a slot boundary."""
        self.clear_unconfirmed()
        self.withdrawing = bool(self._p4_lent)
        if (self.role == IRS and self._breakin_armed and not self._outbuf
                and not self._qrt_pending and self._qrt_keyed is None):
            # The changeover was to acknowledge this packet in its own slot.
            self._breakin_pending = self._breakin_armed = self._breakin_invited = False
            sl, status = self._breakin_packet
            self._repeat_pending = (sl, status, CS_ACK, self.rx_seq), CS_ACK
            self._send_packet_reply(CS_ACK, status)

    @_owner_operation
    def on_host_over(self) -> None:
        """Hand the link to the peer once the transmit buffer is sent and
        confirmed. Latent while we are the IRS. [PTC hostmode %Q, and %O as ISS]"""
        if self.state == State.CONNECTED:
            self._over_pending = True

    @_owner_operation
    def on_host_breakin(self) -> None:
        """Take the link now, by force. [PTC hostmode %I, and %O as IRS]"""
        if self.state == State.CONNECTED and self.role == IRS:
            self._breakin_pending = True
            self._breakin_invited = False

    @_owner_operation
    def on_host_changeover(self) -> None:
        """Reverse the link: break in if receiving, hand over if sending. [%O]"""
        (self.on_host_breakin if self.role == IRS else self.on_host_over)()

    def _entry_close_slots(self) -> int:
        """Extra slots for an entry the peer may already have read."""
        packet = self._inflight
        if (self.state != State.CONNECTED or self.role != ISS
                or packet is None or not packet.entry or self._entry_rung
                or self._refused_burst or self._entry_window_truncated
                or not self.upgrade_unanswered or not getattr(self.io, 'p3_grant_intact', False)):
            return 0
        copies = packet.sent_at_level
        if not 0 < copies < UPGRADE_SILENCE_CYCLES:
            return 0
        if not self._entry_p1_current:
            # The driver clears P1 evidence as it opens each reply window.
            # Allow the first copy and a continuous run of full, owned grants.
            if not self._upgrade_reply_owed or self._entry_window_observed:
                return 0
            full = self._upgrade_requests - self._entry_partial_requests
            if copies > 1 and (self._receive_opportunity is None or full != copies - 1):
                return 0
        # The current answer can finish decoding behind the next key. Count
        # completed waits so that slot still carries the same entry.
        completed = copies - int(self._upgrade_reply_owed)
        return min(UPGRADE_SILENCE_CYCLES - completed, GOODBYE_PLACE_TICKS - 1)

    @_owner_operation
    def on_host_disconnect(self, *, local: bool = True) -> None:
        # Standing rule "never fix a stall by disconnecting": internal
        # P1 callers require stock reference facts (12-12) §7's 70 undecoded cycles.
        if (not local and getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR1
                and self.state == State.CONNECTED and not self._qrt_pending
                and not self.p1_link_lost):
            return
        if self.entry_pending and self._entry_close_limit:
            return
        if (local and self.answering_grant and not self._p3_entry_confirmed
                and (prepare := getattr(self.io, 'prepare_p1_entry_goodbye', None)) is not None):
            self._entry_close_limit = self._entry_close_slots()
            if not self._entry_close_limit:
                prepare(local=True)
        # The PTC sends its last text before its QRT (PTC-IIIusb 4.1 6.37), so
        # the first disconnect leaves the wait to its own answer or limit.
        if self._mail_cs4_wait is not None and self._qrt_pending:
            self._end_mail_unconfirmed()
            return
        if (self.state == State.CONNECTED
                and (self.entry_pending or self.io.uninvited_entry)
                and not self._entry_close_limit
                and getattr(self.io, "no_p3_fallback", False)):
            prepare = getattr(self.io, 'prepare_p1_entry_goodbye', None)
            if prepare is None or not prepare():
                self.retain_unconfirmed('unconfirmed P3 entry; no current P1 close evidence')
                self.io.log("closing unconfirmed P3 attempt without a P1 goodbye "
                            "(--no-p3-fallback)")
                self.on_host_abort()
                return
        if self.state == State.CONNECTING:
            self.on_host_abort()
            return
        if self.state != State.CONNECTED or self._rx_close_pending:
            return
        if self._disconnect_ticks is None and not self.said_goodbye:
            self._disconnect_ticks = 0
            self._disconnect_id_ticks = None
        self._qrt_pending = True
        self._peer_wants_us_sending = False
        self._p3_data_turn_grant = False
        self._p3_empty_turn_grant = None
        if self.role == IRS:
            self._breakin_pending = True     # QRT rides a packet, so we must send
            self._breakin_invited = False
            self.goodbye_breaks_in = (getattr(self.io, "protocol", None)
                                      == spec.Protocol.PACTOR1)
        elif (packet := self._inflight) is not None and not packet.payload:
            if packet.sent_sl is None:
                self.requeue_inflight()
            elif not self._outbuf and packet is not self._goodbye_over:
                # Queued text must never take a keyed idle's counter. In P3
                # even the QRT bit goes unread if the peer holds that idle.
                self._goodbye_over = packet
                if getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3:
                    packet.unanswered = 0
                else:
                    self.requeue_inflight()

    @_owner_operation
    def on_rx_ack_emitted(self) -> None:
        """The driver emitted the ACK owed to a received QRT."""
        if self._rx_close_pending:
            watch = getattr(self.io, "rx_close_watch", None)
            if watch is not None:
                self.close_watch = watch()
            self.peer_closed = True
            self._finish_disconnected()

    @_owner_operation
    def on_cs_emitted(self, cs_index: int) -> None:
        """A control actually reached the transmit seam, rather than its queue."""
        if (cs_index != getattr(self, '_p3_memory_cs', None)
                or cs_index in (CS_BREAKIN, CS_SPEED_UP, CS_NAK, CS_CYCLE_TOG)):
            self._p3_memory_epoch = getattr(self, '_p3_memory_epoch', 0) + 1
        op = self._receive_opportunity
        if op is not None and self.role == IRS:
            self._p3_settle_reception(op)
        elif self.role == IRS:
            trial = self._p3_irs.wire_trial
            if trial is not None and trial.reply is None:
                if trial.direct_data and not trial.direct_settled:
                    self._p3_spend_wire_trial(1)
                trial.direct_data = False
                trial.direct_settled = False
        wire = self._p3_irs.wire_trial
        if wire is not None and wire.reply is not None and cs_index == wire.reply:
            wire.reply_emitted = True
        if wire is not None and cs_index == 1 - wire.saved and self.rx_seq == wire.counter:
            # The opposite of the saved word on the air rejects the trial,
            # whatever chose it: the peer re-cuts at the old level.
            wire.rejected = True
        if wire is not None and cs_index in (CS_ACK, CS_REQUEST) and self._rx_seen:
            # WHY: the trial's saved word is history, not parity, and the stock
            # ISS alternates from whatever acknowledged. WS8EOC-40 12-18
            # 17:12:45Z took the rejection CS1 on seq=3 (after our CS6 on 2),
            # then repeated seq=0 eleven times against parity's CS1.
            # The rejection word holds the trial's own counter even when a
            # late CRC has already taken the next one: K4MSU-80 12-19 02:13Z
            # re-sent seq=1 twenty-three times against CS1 read as its ACK.
            held = (wire.acquisition.counter if cs_index == 1 - wire.saved
                    else self.rx_seq)
            self._p3_irs.ack_phase = cs_index ^ (held & 1)
        self._p3_memory_cs = cs_index
        self._refused_cycles = 0            # the seam keyed: it is not stuck
        keyed = getattr(getattr(self.io, 'peer', None), '_p3_keyed_word', None)
        opening_receipt = (getattr(self.io, '_p3_answering_changeover', False) is True
                           or getattr(keyed, 'policy', False) is True)
        if cs_index in (CS_BREAKIN, CS_NAK, CS_CYCLE_TOG) or opening_receipt:
            self._p3_irs.wire_trial = None
        st = self._p3_irs
        if (st.down is not None and st.down.word == CS_NAK
                and (cs_index != CS_NAK or opening_receipt)):
            if opening_receipt:
                st.ack_run = None
            if self._p3_changeover_id is not None and cs_index == CS_ACK:
                # CS1 opens at SL1, so earlier missed DATA cannot ask for another descent.
                st.expected_level = 1
            st.down = None
        run = st.ack_run
        if run is not None:
            copy_ack = self.p3_copy_ack
            if op is None and self._repeat_pending is not None and (run == 3 or run < 0):
                # A deferred alternate can key after its receive window closes.
                copy_ack = 1 - st.ordinary_word
            if cs_index in (CS_ACK, CS_REQUEST):
                if run and cs_index == st.ordinary_word:
                    if abs(run) < 3:
                        st.ack_run = run + (1 if run > 0 else -1)
                elif cs_index != copy_ack:
                    st.ack_run = 0
                elif run == 3:
                    self.io.log(f"P3 trying CS{cs_index + 1} for repeated seq={self.rx_seq}")
                    st.ack_run = -1
                else:
                    st.ack_run = 1
                if cs_index == copy_ack:
                    st.ack_phase = cs_index ^ (self.rx_seq & 1)
            elif cs_index == CS_NAK and abs(run) == 3 and not opening_receipt:
                if copy_ack == CS_NAK:
                    self.io.log(f"P3 sending CS5 for late repeats of seq={self.rx_seq}")
            else:
                st.ack_run = 0
        if cs_index in (CS_ACK, CS_REQUEST):
            st.ordinary_word = cs_index
        if op is not None:
            op.plain_ack = None
        # WHY: stock reference facts (12-12) section 5.5 / P3-GEAR-1217 section 2:
        # CS5 acknowledging a changeover is an SL5 grant, not a descent.
        if (self.role == IRS and getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR3
                and cs_index in (CS_NAK, CS_ACK) and not opening_receipt):
            if cs_index == CS_NAK:
                st.ack_phase = 0
                if st.ack_run is None:
                    st.ack_run = 0
            if st.opening_level is not None and st.opening_failures >= 2:
                if st.down is None:
                    st.down = _P3DownRequest(st.opening_level, st.opening_level - 1,
                        self._expected_seq, self._receive_opportunity_serial, CS_ACK, self._p3_rx_errors)
                    st.expected_level = st.down.target
                st.opening_level = None
            elif (cs_index == CS_NAK and st.down is not None
                    and st.down.word == CS_ACK
                    and self._p3_rx_errors >= st.down.failed_at + self.cfg.p3_max_down):
                origin = st.down.target
                st.down = _P3DownRequest(origin, max(1, origin-1), self._expected_seq,
                    self._receive_opportunity_serial, failed_at=self._p3_rx_errors)
            elif cs_index == CS_NAK and st.down is None and st.opening_level is None:
                origin = st.expected_level or self._p3_rx_sl or self.cfg.min_sl
                cycle_pending = False
                if self._repeat_pending is not None:
                    (origin, status, _, _), _ = self._repeat_pending
                    cycle_pending = bool(status & spec.STATUS_LONG_CYCLE) != self._cycle_long
                st.down = _P3DownRequest(origin, max(1, origin - 1),
                    self._expected_seq, self._receive_opportunity_serial, cycle_pending=cycle_pending)
                if self._p3_rx_errors >= self.cfg.p3_max_down:
                    self._p3_unread_down_sent = True
                    self.io.log(f"P3 MAXDown={self.cfg.p3_max_down}: "
                                f"{self._p3_rx_errors} failed receive opportunities "
                                f"-> CS5 sent; SL{origin}->SL{st.down.target}")
        pending, self._repeat_pending = self._repeat_pending, None
        if cs_index in (CS_BREAKIN, CS_SPEED_UP, CS_NAK, CS_CYCLE_TOG):
            self._repeat_answer, self._repeat_run = None, 0
            if (pending is not None and pending[1] == CS_SPEED_UP
                    and cs_index == CS_SPEED_UP and pending[0][2] == CS_ACK):
                self.io.log(f"{self.cfg.repeat_gear} identical packets answered "
                            f"identically -> ask the peer for SL{pending[0][0] + 1} instead")
        elif (pending is not None and pending[1] == CS_ACK
              and cs_index in (CS_ACK, CS_REQUEST)):
            # CS2 may be the physical ACK for an odd counter. The pending
            # packet records its logical intent before the PTC parity mapping.
            key = pending[0]
            self._repeat_run = self._repeat_run + 1 if key == self._repeat_answer else 1
            self._repeat_answer = key
        if (self._turn_ack_pending
                and (self._qrt_peer_packet is None or cs_index in (CS_ACK, CS_REQUEST))):
            if self._qrt_peer_packet is not None:
                self._qrt_peer_acked = self._qrt_peer_packet
            self._turn_ack_pending = self._turn_ack_owed = False
        if cs_index == CS_CYCLE_TOG and self.role == IRS \
                and self._cycle_request is not None:
            self._cycle_command_emitted = True
        if (cs_index == CS_NAK and opening_receipt and self.role == IRS
                and getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR3):
            # WHY: the stock changeover answer: T opens the new sender at
            # SL5; T again asks for a repeat, and after two failures P drops
            # it to SL4, as S's opening does from SL3.
            st = self._p3_irs
            st.opening_level, st.opening_failures = 5, 0
            st.opening_failure_start = self._p3_rx_errors
            st.expected_level = 5
        if (cs_index == CS_SPEED_UP and self.role == IRS
                and getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR3):
            st = self._p3_irs
            # WHY: P3-GEAR-1217 section 4 / WS8EOC-40 18:42Z: only an
            # actual emission owns a bounded trial; held words cannot renew it.
            packet = (self._p3_rx_sl, self.rx_seq, self.rx_progress)
            wire = st.wire_trial
            repeated_trial = wire is not None and wire.blocks_new_trial
            if (st.request is None and self._p3_climb_from is None
                    and packet != st.last_request and not repeated_trial):
                st.last_request = packet
                opening = opening_receipt
                origin = self._p3_rx_sl or self.cfg.min_sl
                # The extra window is conservative LOCAL acquisition grace
                # (P3-GEAR-1217 section 3), not a measured stock retry rule.
                st.request = _P3ClimbRequest(origin, self.rx_seq,
                    self._receive_opportunity_serial, self.cfg.p3_max_try + 1, opening,
                    phase=None if op is None else (op.crc_phase if op.crc_phase is not None
                                                   else op.packet_phase))
                if not opening and self._rx_seen:
                    st.wire_trial = _P3WireTrial(
                        st.ordinary_word if st.ordinary_word is not None else (1 - (self.rx_seq & 1)),
                        self.rx_seq, st.request)
                st.clean_after = self._receive_opportunity_serial
                self._clean_run = 0
                st.expected_level = 3 if opening else origin + 1
                st.unconfirmed_target = True
                if opening:
                    st.opening_level, st.opening_failures = 3, 0
                    st.opening_failure_start = self._p3_rx_errors
                self._p3_unread_started = self._receive_opportunity_serial
                self._p3_unread_down_sent = False
                self._p3_climb_from = origin
                self._p3_climb_tried = False
        # The radio reports physical CS1/CS2, whose index1 is also the ARQ's
        # logical REQUEST. The existing terminal-pending gate admits only the
        # final ACK; do not reinterpret that physical index as a logical NAK.
        self.on_rx_ack_emitted()

    @_owner_operation
    def on_host_abort(self) -> None:
        self.close_watch = None
        contact_ended(self, 'host abort')
        self._finish_disconnected()

    # ==================================================================== #
    # RX events — a decoded control signal or a decoded data packet
    # ==================================================================== #
    @_owner_operation
    def on_rx_connect(self, mycall: str, dxcall: str,
                      variant: str = "normal") -> None:
        """Peer's connect burst decoded (we are being called).

        `variant` is the kind of call it was, as `CONNECT_PREFIXES` names them;
        a robust call reaches here once the branch-B reader labels one.
        """
        if self._scan_hold or self.state not in (State.LISTENING, State.CONNECTING):
            return
        if not self.io.contact_ready():
            self.io.log("previous contact still has host output -- call ignored")
            return
        if variant.lower() not in CONTYPE_ACCEPTS[self.cfg.contype]:
            self.io.log(f"CONType {self.cfg.contype} does not answer a "
                        f"{variant.lower()} call -- ignored")
            return
        if self.state == State.CONNECTING and mycall.upper() != self.dxcall:
            # A CONNECT BURST NAMES THE CALLED PARTY AND NOBODY ELSE
            # (docs/protocols/pactor/pactor-connect-frames.md sec 3 and sec 6:
            # one address section, and it is the callsign being called), so off
            # the air `mycall` is empty and the station keying it cannot be
            # identified at all. That is enough to answer while we are LISTENING,
            # which is what a called station does with anything naming it. It is
            # not enough to abandon a call already on the air for: taking it made
            # this station drop its own outgoing call, become the IRS to a station
            # it could not name, and report the link with an empty dxcall.
            #
            # A call is answered with CS1 or CS4, or with the peer's first data
            # packet. A connect burst is neither, and refusing it leaves our own
            # call standing.
            self.io.log("a connect burst is not an answer to our call "
                        "-- still calling")
            self.note_peer_heard()
            return
        self.role, self.answering = IRS, True
        self.caller_unread = True
        self.connect_variant = variant.lower()
        # from our view the peer's dxcall is us, its mycall is the far end
        self.mycall, self.dxcall = dxcall.upper(), mycall.upper()
        self._enter_connected()
        self.io.send_cs(CS_ACK)                           # confirm the link

    def _peer_answered(self, *, valid: bool = True) -> None:
        """A decoded frame from the peer: whatever we last changed, it followed.

        The bar is a DECODE, which is why this sits in the two RX handlers rather
        than beside `note_peer_heard`. An upgrade is confirmed by the far end
        being read, once; after that a fade is a fade and not a refusal.

        It records PRESENCE as well, because a decode is the strongest presence
        there is and the two arrive in the same instant. That matters most for
        the frames this station reads and then discards on its role: a stranded
        ISS is handed the other ISS's packets and drops them below, and that
        discard is the deafness `_on_nak`'s yield exists to break.
        """
        if valid and self.cfg.host_error_limit is not None:
            self._host_sync_packets = 0
            self._host_air_errors = 0
            self._silent_cycles = self._unrepaired = 0
            if self._inflight is not None:
                self._inflight.retries = 0
        self._unanswered_upgrade = None
        self._subtick = 0                    # a long cycle restarts at an answer
        self._upgrade_granted = False
        # AND IT COUNTS, because one decision needs the evidence to have a floor
        # rather than a last instant: `ptc._p1_cs_for` may only command a peer's
        # rate down on a link that has read that peer at all, and a link on which
        # nothing has ever decoded has no peer to command (see `_command_100`).
        # Per link -- `_enter_connected` clears it -- so what a previous contact
        # read can never stand in for this one.
        self.peer_reads += 1
        self.note_peer_heard()

    @property
    def robust_setup(self) -> bool:
        """A robust answer was read and the callee has not yet taken our callsign."""
        return self.state == State.CONNECTING and self.robust_answer is not None

    @_owner_operation
    def on_rx_robust_answer(self, entry: int) -> None:
        """The called station answered our Robust Connect: link setup begins.

        The answer is a word of the modem's 20-bit CS-burst table, not a
        PACTOR-1 control signal, so `on_rx_cs` never sees it; KB5LZK sent entry 0
        at the turnaround its CS1 keeps, every cycle, through our quiet ones.
        An answer is not a link: KA3ZAI answered with entry 3 and then repeated
        P2 CS1 to every callsign packet we keyed (2026-12-11). The link is up
        once the callee takes our callsign (`on_robust_callsign_taken`); until
        then this end stays CONNECTING with the arm sending and nothing else
        keyed.
        """
        if self.state != State.CONNECTING or self.role != ISS \
                or self.connect_variant != "robust" or self.robust_answer is not None:
            return
        self.io.log(f"robust answer entry {entry} -> link setup")
        self._connect_retries = 0
        self._peer_answered()
        self._open_link()
        self.robust_answer = entry

    @_owner_operation
    def on_robust_callsign_taken(self, *, announce: bool = True) -> None:
        """The callee took our callsign: the robust link is up.

        P2 CS2 (`ptc.take_bridge_ack`) and entry 6 (`ptc.take_bridge_grant`)
        say so today; a PACTOR-4 entry 7 would say it here too. An arm with no
        callsign exchange calls this on the answer itself. A forced P3 entry
        has no such word: it runs the link unannounced until the peer answers
        the entry, and `announce_link` reports it then.
        """
        if self.robust_setup:
            if announce:
                self._declare_connected()
            else:
                self._to(State.CONNECTED)

    def confirm_p3_entry(self) -> None:
        """A decoded P3 answer ends acquisition, independently of byte credit."""
        self._p3_entry_confirmed = True
        self.entry_pending = False
        self._unanswered_upgrade = None
        self._upgrade_granted = self._upgrade_asked = False
        self._upgrade_reply_owed = self._upgrade_owned_grant = False
        self._entry_p1_current = False
        self._entry_reply_credits.clear()
        self._entry_quiet_cycles = self._entry_p1_words = self._entry_undecoded = 0

    @_owner_operation
    def on_rx_cs(self, cs_index: int) -> None:
        """A 20-bit control signal decoded from the IRS."""
        if self._entry_local_close:
            return
        self.io.log(f"rx CS {_CS_NAMES.get(cs_index, cs_index)}")
        if self._rx_close_pending:
            return
        if cs_index not in _CS_NAMES:
            return
        if self.rx_listener is not None:
            self._tell_rx(word=cs_index)
        self._note_peer_control(cs_index)
        if cs_index in _CS_NAMES:
            # Standing rule / stock reference facts (12-12) §7: a repeated control
            # still interrupts the run of undecoded P1 cycles.
            self.note_p1_decoded()
        self._peer_answered()
        after_cs4 = self._p3_cs4_last
        if cs_index in _CS_NAMES:
            self._p3_cs4_last = cs_index == CS_SPEED_UP
        if self._terminal_confirm_pending:
            # PtcHost maps the marker's selected physical response to ACK.
            # Repeating the preceding QRT's answer cannot settle this distinct
            # marker, and neither can a gear command.
            if cs_index == CS_ACK and self._terminal_confirm_emitted:
                self.goodbye_acked = True
                self.io.log("P3 terminal marker acknowledged -> link down")
                self._finish_disconnected()
            return
        if self.robust_setup:
            return                    # the robust bridge reads its own answers
        if self.state == State.CONNECTING and self.role == ISS and cs_index == CS_ACK:
            self._enter_connected()   # confirm via CS -- secondary; the robust path
            return                    # is a CRC-valid frame (see on_rx_packet)
        if self.state == State.CONNECTING and self.role == ISS and \
                cs_index == CS_BREAKIN:
            # A BREAK-IN is also an answer: a Winlink RMS hears the call, takes
            # the channel, and sends its greeting. Only ACK was accepted here, so
            # such an answer was decoded and then discarded, and the link never
            # came up.
            #
            # This rests on the published "forces a break-in" and on nothing else.
            # It used to cite the off-air captures as well -- every link-setup
            # reply shrike had decoded read as a break-in -- and that reading is
            # withdrawn: those are PACTOR-1 bursts, and PACTOR-1's codewords are
            # closed under bit reversal, so they were the speed-change signal read
            # backwards. See ptc._logical_cs, which is where a PACTOR-1 link's
            # codewords are translated; nothing on this path is PACTOR-1.
            self._enter_connected()
            self._yield_link()        # it asked for the channel; give it
            return
        if self.state not in (State.CONNECTED, State.DISCONNECTING):
            return
        if (getattr(self.io, "protocol", self._ladder.protocol) == spec.Protocol.PACTOR3
                and cs_index in _CS_NAMES):
            self.confirm_p3_entry()
            if (self.role == ISS and cs_index == CS_NAK
                    and self._inflight is not None and self._inflight.entry
                    and self._inflight.sent_at_level):
                # The first answer to setup selects the opening level. CS5
                # opens at SL5; subsequent CS5s reject ordinary data there. The
                # counter goes on from the entry's: CS4 openings are read at 3
                # behind an entry of 2, and a peer closes on a counter that skips.
                self._sl = self._peer_sl = min(5, self._top)
                if self._sl > 1:
                    self._p3_next_trial_from = self._sl - 1
                    self._p3_cs5_opening = True
                self._inflight.p3_ack = self._p3_ack_next = CS_ACK
                self._rx_this_cycle = True
                self.io.log(f"P3 entry answered CS5 -> ordinary traffic at SL{self._sl}")
                self._on_ack(plain_ack=False)
                return
        if self.role != ISS:
            if cs_index == CS_BREAKIN:
                # ALREADY THE IRS. CS3 is never bare, so the only thing that can
                # put one on the air is the peer's own changeover packet, and the
                # peer is the station already holding the link -- this is the head
                # of a packet whose 840 ms we did not read, not a request for a
                # channel we have already given up. The answer to it is the repeat
                # request `on_cycle` sends below, and the answer it must NOT get is
                # the link-dead budget: `_silent_cycles` is there for a peer that
                # has stopped transmitting, and a codeword at zero bit errors from
                # a station keying a packet every cycle is the refutation of that.
                #
                # MEASURED, WS8EOC 2026-08-09, three sessions. Each yielded
                # correctly, read one packet, and then spent its whole budget on
                # cycles in which the peer's changeover packet was on the air with
                # its head decoding at zero errors -- "no decodable traffic from
                # the peer -> abort", against a station the operator could hear.
                # This is `_on_nak`'s rule read from the receiving side: the budget
                # counts SILENCE, and this is not silence.
                #
                # Only CS3, and it also clears the strand count below: a packet
                # head is the peer holding the SENDING role, which is the one
                # reading under which nothing is stranded at all.
                self._silent_cycles = 0
                self._peer_receiving = 0
                if (self._qrt_pending and 0 < self._qrt_turn_wait < QRT_TURN_TICKS
                        and not self._rx_seen):
                    self._qrt_turn_head = True
                return
            # ANY OTHER CODEWORD IS THE PEER BEHAVING AS AN IRS TOO -- the strand
            # both ends of a lost turnaround fall into, and until now the budget
            # was the only thing that ended it, which ends it by hanging up on a
            # station that is answering every cycle. `RECLAIM_CODEWORDS` carries
            # the reading and the count; what reaches here is one bare codeword,
            # decoded at zero errors in the slot the grid says an answer is due
            # in, from a station we already hold the receiving role against.
            #
            # Not before the caller's first packet. Until then nobody holds the
            # sending role on this link, and a codeword is our own answer heard
            # back or another station's: 2026-12-12 16:45Z a caller that never
            # took our CS1 kept calling, then two CS4s turned us into an ISS
            # keying empty packets at nobody.
            if self.caller_unread:
                return
            self._peer_receiving += 1
            if self._peer_receiving == RECLAIM_CODEWORDS:
                self.io.log(f"{RECLAIM_CODEWORDS} codewords and no packet -- "
                            f"the peer is receiving too -> take the link back")
            return
        if (self._mail_cs4_wait is not None and cs_index == CS_CYCLE_TOG
                and self._inflight.sent_at_level > 0
                and self._inflight.status & spec.STATUS_LONG_CYCLE):
            # Only a peer that read the field knows it asked for the long cycle,
            # so the grant is the validating word and is followed like any CS6.
            # WS8EOC 40 m 11-07 granted SL2 seq=1 on every long cycle for a
            # minute while the wait re-keyed it short.
            self._mail_cs4_wait = self._mail_cs4_candidate = None
        if (self._mail_cs4_wait is not None and cs_index == CS_REQUEST
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                and self._inflight.sent_at_level > 0
                and not self._inflight.status & spec.STATUS_QRT):
            # The peer asking for the retained counter again says it does not
            # hold the field, which is the question the wait asks; the request
            # is then read like any repeat, so MAXTry returns a trial and later
            # CS5s step down. WS8EOC 40 m 11-08 asked for SL2 seq=1 with CS1 and
            # then sent 28 CS5s while the wait re-keyed it at SL2 for 56 cycles.
            # A CS5 alone names no counter: a peer holding the field can still
            # fail the copies after it, so it leaves the wait standing. So does a
            # goodbye: a CS5 after the request would re-cut it, and the peer's
            # ACK of the shortened QRT field closes the link on the suffix.
            self._mail_cs4_wait = self._mail_cs4_candidate = None
        if self._mail_cs4_wait is not None:
            self._rx_this_cycle = True
            if (cs_index == CS_ACK
                    and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                    and self._inflight.sent_at_level > 0):
                self._mail_cs4_wait = None
                self._mail_cs4_candidate = None
                self._on_ack()
                return
            if cs_index == CS_BREAKIN and self.cfg.p3_mail_cs4_breakin == "yield":
                self._mail_cs4_yield("CS3")
                return
            # CS3 heads the peer's own packet, which now holds the air where
            # our next field would go; keying over it is never right.
            self._mail_cs4_ceded |= cs_index == CS_BREAKIN
            if cs_index == CS_SPEED_UP:
                self._mail_cs4_answers += 1
                if self._mail_cs4_answers >= P3_CS6_HOLD_REPEATS:
                    # A stock IRS that repeats one gear word this long has
                    # gone silent after it (P3-SPEED-CYCLE-POLICY-0922), and
                    # a field it has answered this often draws nothing else.
                    self.io.log(f"P3 mail CS4 wait: the peer answered the retained "
                                f"field with CS4 {self._mail_cs4_answers} times")
                    self._end_mail_unconfirmed()
                    return
            self._mail_cs4_resend()
            return
        if (cs_index == CS_SPEED_UP and self._inflight is not None
                and self._inflight is self._mail_cs4_candidate):
            self._mail_cs4_wait = 0
            self._mail_cs4_answers = 1
            self._mail_cs4_ceded = False
            self._rx_this_cycle = True
            self.io.log(f"P3 mail repeated CS4: waiting for validating CS1/CS2; "
                        f"seq={self._inflight.seq}, {len(self._inflight.payload)}B retained")
            self._mail_cs4_resend()
            return
        if cs_index == CS_BREAKIN:
            self._yield_link(acked=True)                    # "forces a break-in"
            return
        if (self._inflight is not None
                and self._inflight.status & spec.STATUS_QRT
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3):
            if cs_index == CS_SPEED_UP:
                self.io.log(f"[speed] RX CS4 ignored: QRT in flight; "
                            f"staying at SL{self._sl}")
            if self._inflight is not self._qrt_keyed:
                return
            self._rx_this_cycle = True
            if cs_index == CS_ACK:
                self._on_ack()
            elif cs_index in (CS_REQUEST, CS_NAK):
                self._on_nak(speed_down=cs_index == CS_NAK)
            return
        # EVERY OTHER CODEWORD ANSWERS THIS CYCLE'S PACKET, and each answers HERE,
        # in the cycle the control signal arrived in -- which is the cycle the peer
        # is timing us against. The tick below would otherwise send a SECOND packet
        # on top of it, into the 0.29 s the peer answers in, and charge a second
        # retry for it; two 0.96 s packets do not fit in a 1.25 s cycle at all.
        #
        # Unreachable until the control-signal decoder started working: no answer
        # decoded means no path through here, so every cycle of every session so
        # far was driven by the tick alone.
        #
        # It is also where the stint we took closes: a codeword from the peer is
        # the peer receiving, so nothing more of its own is in the air behind it.
        self._rx_this_cycle = True
        self._stint_tail = False
        self.note_peer_answering()
        if (cs_index == CS_ACK and self.cfg.p3_unkeyed_answer == "parity"
                and self._inflight is not None and self._inflight.offered
                and self._inflight.sent_sl is None
                and not self._inflight.breakin and not self._inflight.entry
                and self.role == ISS
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3):
            self._p3_unkeyed_ack()
            return
        if (cs_index == CS_REQUEST and self._inflight is not None
                and self._inflight.sent_sl is not None):
            # Asked for the packet after it, the peer holds the trial.
            self._settle_p3_unsettled()
        gear_hold = ((getattr(self.io, "p3_tx_gear_hold", False) or self._stock)
                     and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3)
        if (getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                and cs_index == CS_CYCLE_TOG
                and self._inflight is not None
                and (self._p3_tx_gear_command == CS_CYCLE_TOG
                     or self._inflight.cs6_tail_from is not None)):
            if self._inflight.cs6_tail_from is not None:
                self._inflight.cs6_tail_echoes += 1
                if (self._inflight.cs6_tail_echoes >= P3_CS6_TAIL_ECHOES
                        and not self._outbuf and not self._qrt_pending):
                    self._release_cs6_tail()
                else:
                    self._repeat_cs6_tail(echo=True)
                return
            # A repeated grant may still answer the packet preceding this one.
            # Do not discard the first frame at the granted length on that
            # ambiguous evidence (WS8EOC/VE3KPG long-cycle login failures).
            # A distinct ACK or gear command ends the hold; role changes reset it.
            self._cs6_held += 1
            limit = (P3_CS6_UNSETTLED_REPEATS if self.cfg.p3_cs6_restore
                     else P3_CS6_CLOSE_REPEATS)
            if self._cs6_held >= limit:
                if self._inflight is self._cs6_restored:
                    self._give_up(f"P3 repeated CS6 x{self._cs6_held} over the "
                                  f"restored seq={self._inflight.seq}")
                    return
                held = self._p3_unsettled
                if (held is not None and held.unsettled_by == CS_CYCLE_TOG
                        and held.seq == (self._inflight.seq - 1) % SEQ_MOD):
                    if self.cfg.p3_cs6_restore:
                        self._restore_cs6_unsettled(held)
                    else:
                        self._give_up(f"P3 held CS6 x{self._cs6_held} with "
                                      f"unsettled seq={held.seq}")
                    return
            if (self._stock and self._cs6_held >= P3_CS6_HOLD_REPEATS
                    and not self._tail_released):
                self.io.log(f"P3 repeated CS6 x{self._cs6_held}: the peer is not "
                            f"taking the {'long' if self._cycle_long else 'short'} "
                            f"frame -> revert the cycle, seq={self._inflight.seq} "
                            f"unacknowledged")
                self.cycle_long = not self._cycle_long
                self._p3_tx_gear_command = None
                self._on_nak(speed_down=False)
                return
            if (self._cs6_held % P3_CS6_DOWN_REPEATS == 0
                    and self._p3_unsettled is None and self._sl > self.cfg.min_sl):
                self.io.log(f"P3 repeated CS6 x{self._cs6_held}: seq={self._inflight.seq} "
                            f"unread at SL{self._sl} -> SL{self._sl - 1}")
                self._on_nak(speed_down=False, cs6_down=True)
                return
            self.io.log(f"P3 repeated CS6: retaining seq={self._inflight.seq}, "
                        f"{len(self._inflight.payload)}B unacknowledged, "
                        f"{'long' if self._cycle_long else 'short'} cycle")
            self._on_nak(speed_down=False)
            return
        if (cs_index != CS_CYCLE_TOG and self._inflight is not None
                and self._inflight.cs6_tail_from is not None):
            self._inflight.cs6_tail_echoes = 0
        if cs_index != CS_CYCLE_TOG and self._p3_tx_gear_command == CS_CYCLE_TOG:
            if cs_index != CS_REQUEST:
                self._p3_tx_gear_command = None
        if (cs_index == CS_NAK and self.cfg.p3_breakin_cs5 == "accept"
                and self._inflight is not None and self._inflight.breakin
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3):
            # A CS5 ANSWERING A CHANGEOVER TAKES IT AND OPENS THE TURN AT SL5,
            # as CS4 opens it at SL3 below. PIII_Complete_1 answers three
            # changeovers CS5 (6.52, 65.88, 70.52 s) and each new ISS sends
            # counter 1 at SL5 next, read there. Keying the changeover again
            # is what WS8EOC 11-14 15:53Z answered CS5 x6, then CS5 to every
            # SL1 copy of counter 1.
            level = min(5, self._top)
            self.io.log(f"P3 CS5 to our changeover: acknowledged, the turn "
                        f"opens at SL{level}")
            if self._sl < level:
                self._sl = self._peer_sl = level
                self._p3_next_trial_from = level - 1
                self._p3_cs5_opening = True
            self._on_ack(plain_ack=False)
            return
        if (cs_index == CS_NAK and self._inflight is not None
                and self._inflight.cs5_opening and self._inflight.trial_from is not None
                and self._inflight.copies + 1 < self.cfg.p3_established_stall_repeats):
            # A CS5 AGAIN ON THE OPENING IS ITS REPEAT, AT SL5. No recording
            # holds one, so this follows the CS4 opening: AI4Y heard K4MCK's
            # CS4 again at 305.15 s (seg-0049) and sent at SL3 again. Walking
            # down instead leaves the IRS listening above us, as on 11-14.
            self.io.log(f"CS5 again on the SL{self._sl} opening, counter "
                        f"{self._inflight.seq} -> repeat at SL{self._sl}")
            self._on_nak(speed_down=False, max_try=False)
            return
        p3_cs4 = (cs_index == CS_SPEED_UP and self._inflight is not None
                  and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3)
        top_cs4 = (p3_cs4 and self.cfg.p3_repeated_cs4 == "repeat"
                   and self._inflight.sl >= self._top)
        # AN SCS IRS SAYS CS4 ONCE PER ACKNOWLEDGEMENT. CS4 stands in for one
        # CS1/CS2 of the alternation and moves the IRS's receiver to the next
        # level, where it listens for the next counter. It acknowledges that
        # packet, the trial, with the counter's parity word. A trial it cannot
        # read draws CS4 again -- the same word twice is the repeat request, as
        # with CS1/CS2 -- and one more failure draws the parity word of the
        # packet it holds, with its receiver back on the lower level. So a CS4
        # that follows a CS4 acknowledges nothing on either counter, and
        # neither does any CS4 over a trial.
        #
        # 34 trials between 09-20 and 12-08 drew CS4. Repeated at the trial
        # level, 14 of 20 were then acknowledged and 6 drew the held packet's
        # word, after which the lower level was read at once. The 14 we
        # credited instead all drew that word next and the trial was never
        # acknowledged: WS8EOC 40 m 12-08 21:13Z (counter 3 at SL3, the
        # body's last 174 bytes, EOT and checksum; no FF) and both 12-05
        # stalls. AI4Y, a stock ISS, sent its SL3 counter 1 again at SL3 on
        # K4MCK's second CS4.
        exempt = (not p3_cs4 or self._inflight.breakin or self._inflight.entry
                  or self._inflight.uninvited)
        repeated_cs4 = (not exempt and not top_cs4
                        and (after_cs4 or (self._inflight.trial_from is not None
                                           and not self._inflight.cs5_opening)))
        parity_cs4 = (not exempt and not top_cs4 and not repeated_cs4
                      and self.cfg.p3_cs4_parity and self._inflight.seq % 2 == 0)
        held = parity_cs4 and self._inflight.cs4_repeats < P3_CS4_PARITY_REPEATS
        if parity_cs4 and not held:
            parity_cs4 = False
            self.io.log(f"CS4 on counter {self._inflight.seq} after "
                        f"{self._inflight.cs4_repeats} parity repeats -> "
                        f"taken as its acknowledgement")
        if cs_index == CS_NAK:
            self._on_nak(speed_down=True)                   # CS5 = NACK + drop one
            if gear_hold:
                self._p3_tx_gear_command = cs_index
        elif cs_index == CS_REQUEST:
            if (self._inflight is not None and self._inflight.cs4_repeats
                    and not self.cfg.p3_cs4_parity):
                # After its CS4s the held packet's word says the IRS still
                # lacks this one, whatever a silent cycle between them hid:
                # the return may re-cut it.
                self._inflight.delivery_uncertain = False
            self._on_nak(speed_down=False, repeat_request=True)
        elif repeated_cs4:
            # The IRS still listens at the trial's level while it says CS4,
            # five times behind a changeover, so those copies spend no MAXTry.
            # The word of the packet it holds does, and returns the trial to
            # the level it climbed from, where the IRS then listens.
            self._inflight.cs4_repeats += 1
            self.io.log(f"CS4 again on counter {self._inflight.seq} at "
                        f"SL{self._inflight.sl} is no acknowledgement -> repeat, "
                        f"{len(self._inflight.payload)}B unacknowledged")
            # No recorded run passes five repeats. A longer one is spent like
            # the held packet's word: MAXTry for a trial, the stall budget below it.
            beyond = self._inflight.cs4_repeats >= self.cfg.p3_established_stall_repeats
            self._on_nak(speed_down=False, max_try=beyond, repeat_request=beyond)
        elif top_cs4 or parity_cs4:
            # AT THE TOP A CS4 IS NOT A DEMAND, so it is the IRS's previous
            # codeword said again: the packet did not arrive. WS8EOC 80 m
            # 2026-09-24 03:47Z answered SL2 to SL5 with CS4 and then our SL6
            # field -- the last 124 bytes of the body, EOT and checksum with
            # them -- with CS4 once more. `p3_cs4_parity` holds a first CS4 on
            # an even counter the same way, as an experiment.
            if parity_cs4:
                self._inflight.cs4_repeats += 1
            # This CS4 may follow delivery; later silence, NAKs or restoration
            # cannot make its suffix safe to send as new data.
            self._inflight.delivery_uncertain = True
            self._inflight.cs5_recut = False
            self.io.log(f"CS4 on counter {self._inflight.seq} at "
                        f"SL{self._inflight.sl} is no acknowledgement -> repeat, "
                        f"{len(self._inflight.payload)}B unacknowledged")
            self._on_nak(speed_down=False, max_try=not held)
        else:
            # CS4 AND CS6 ACKNOWLEDGE, and that is derived rather than quoted. The
            # IRS emits exactly ONE control signal per cycle, and M.1798 §4 spends
            # all six meanings: two acknowledge/request, one forces a break-in, one
            # demands a higher speed level, one is a NACK asking for a repetition
            # and a lower level, one toggles the cycle length. None of the six is
            # "acknowledged, and separately change gear", so a gear command that
            # did not also acknowledge would leave the link unable to both advance
            # and change gear -- it would climb a level per cycle while repeating
            # one packet forever. Which is what this did: CS4 raised `_sl` and fell
            # through, `_inflight` stayed set, and the tick retransmitted.
            trial = climbed = idle_trial = False
            if cs_index == CS_SPEED_UP:
                previous_sl = self._sl
                queued = len(self._outbuf)
                offered = self._inflight
                opening = (getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                           and offered is not None
                           and (offered.breakin or offered.entry))
                if opening and offered.entry:
                    # The CS4 stands in for CS1. CS1 next is a trial unread,
                    # CS2 its acknowledgement.
                    offered.p3_ack = self._p3_ack_next = CS_ACK
                # THE PEER ANSWERED OUR OFFER OF THE CHANNEL WITH "FASTER". KB5LZK
                # 30 m 0926-1949 did, then CS1 and ten CS5s against idle SL1
                # packets, and the link ran out of retries. One idle packet at the
                # next level, with the offer standing on it; MAXTry returns it.
                idle_trial = (not self._outbuf and self._over_offered
                              and not self._idle_trial_spent and self._sl < self._top
                              and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                              and offered is not None and not offered.payload
                              and not offered.entry and not offered.breakin
                              and bool(offered.status & spec.STATUS_CHANGEOVER))
                if idle_trial:
                    self._sl += 1
                    self._peer_sl = self._sl
                    trial = True
                    self._idle_trial_spent = self._idle_trial_offer = True
                    self.io.log(f"[speed] peer asks SL{self._sl} over our offer; "
                                f"queue 0 B, one idle trial at SL{self._sl}")
                elif not opening and ((self._stock and queued <= self._payload_bytes())
                                      or (not queued and getattr(self.io, "protocol", None)
                                          == spec.Protocol.PACTOR3)):
                    # SCS 15.4.2: the ISS "only switches to a higher speed if
                    # there is more data available than the actual speed could
                    # transmit"; the CS4 is then an acknowledgement and a hint.
                    # With nothing queued the next field is idle under either
                    # policy: on 11-21 K4MSU (040944Z) and WS8EOC (154106Z)
                    # took an idle SL4 field once, could not read the next, and
                    # two repeats and three CS5s spent 22.5 s walking it down.
                    self.io.log(f"[speed] peer advises SL{min(self._top, self._sl + 1)}; "
                                f"queue {queued} B, staying at SL{self._sl}")
                else:
                    # A CS4 ANSWERING A CHANGEOVER OPENS THE TURN AT SL3. Stock
                    # ISSs open there (PIII_Complete_1 7.773 s, K4MCK/AI4Y
                    # 288.656 s and three more), and the IRS listens there: of
                    # 50 turns we opened at SL1 or SL2 behind that CS4, none
                    # had its first packet acknowledged, against 274 of 430
                    # behind CS1. It says CS4 up to five more times, then the
                    # changeover's CS1 with its receiver at SL2. An idle turn
                    # opens there too: DL6MAA's 9.023 s field is empty. So does
                    # the packet behind an entry answered CS4: held at SL1 it
                    # drew CS4 five more times, then CS1 and CS5, before the
                    # peer read it there (14 recorded links).
                    if opening and self._sl < min(3, self._top):
                        self._sl = min(3, self._top)
                        self._p3_open_fallback = self._sl - 1
                    else:
                        self._p3_open_fallback = None
                        self._sl = min(self._top, self._sl + 1)
                    climbed = self._sl > previous_sl
                    if (getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                            and climbed):
                        self._peer_sl = self._sl
                        trial = True
                    self.io.log(f"peer asked for the next level -> SL{self._sl}")
            elif cs_index == CS_CYCLE_TOG:
                # CS6 acknowledges AND toggles: the reference IRS's first CS6
                # (17.41 s) answers the packet that raised bit 5, and the ISS's
                # very next packet is a long one on the same raster -- new
                # counter, not a repeat. So the ack below settles the inflight
                # and the next chunk is cut to the new field size by
                # `_payload_bytes`. `LONG_TICKS` carries the raster arithmetic.
                self._cycle_long = (True if self._inflight is not None
                                    and self._inflight.breakin
                                    and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                                    else not self._cycle_long)
                self._subtick = 0
                self.io.log("peer toggled the cycle length -> "
                            f"{'LONG 3.75 s' if self._cycle_long else 'short 1.25 s'}")
            mail_seam = (cs_index == CS_SPEED_UP and self.cfg.p3_mail_cs4_confirm
                         and (getattr(self.io, "p3_mail_active", False)
                              or getattr(self.io, "p3_host_data_active", False)
                              or getattr(getattr(self.io, "app", None), "session", None) is not None)
                         and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                         and self._inflight is not None and self._inflight.breakin
                         and bool(self._inflight.payload))
            self._mail_cs4_candidate = None
            # A CS6 over a packet the peer asked for again may be its own change
            # of cycle rather than an answer: held until the peer says which.
            unsure = (cs_index == CS_CYCLE_TOG and self.role == ISS
                                and self._inflight is not None
                                and self._inflight.repeat_requested
                                and not self._inflight.breakin
                                and not self._inflight.entry
                                and not self._inflight.status & spec.STATUS_QRT
                                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3)
            if (unsure and cs_index == CS_CYCLE_TOG and not self._cycle_long
                    and self._p3_unsettled is None
                    and self._inflight.payload and not self._outbuf
                    and not self._qrt_pending):
                # A pending QRT has a real successor: the goodbye takes the
                # next counter while this field stays provisionally retained.
                # Its reply must still pass the unsettled-field integrity guard.
                # Do not spend the next counter on an idle: once the peer has
                # accepted that counter, rewinding could deliver the tail twice.
                # Retry this counter on the IRS's negotiated short raster. The
                # complete field remains owned here even when only a prefix fits.
                self._inflight.cs6_tail_from = self._inflight.sl
                self._inflight.delivery_uncertain = True
                self._inflight.cs5_recut = False
                self._p3_tx_gear_command = CS_CYCLE_TOG
                self._repeat_cs6_tail()
                return
            # An opening trial returns one rung; otherwise the ACK establishes
            # the level of the packet it answers. Known before the ACK cuts
            # the next packet, so the trial is cut to fit that level's field.
            trial_from = ((self._p3_open_fallback if self._p3_open_fallback is not None
                           else self._inflight.sl if self._inflight is not None
                           else self._established_sl) if trial else None)
            if trial_from is not None:
                self._p3_next_trial_from = trial_from
            self._on_ack(cycle_command=cs_index == CS_CYCLE_TOG,
                         plain_ack=cs_index != CS_SPEED_UP,
                         unsettled=cs_index if unsure else None)
            if mail_seam and self._inflight is not None and self._inflight.payload:
                self._mail_cs4_candidate = self._inflight
            self._idle_trial_offer = False
            if (self._inflight is None
                    and not (self.state == State.CONNECTED and self.role == ISS)):
                self._p3_next_trial_from = None
            if (trial_from is not None and self._inflight is not None
                    and not self._inflight.breakin
                    and not self._inflight.status & spec.STATUS_QRT
                    and not self._inflight.entry and self.role == ISS
                    and self._inflight.sl > trial_from):
                self._inflight.trial_from = trial_from
                self._p3_open_fallback = None
                self._inflight.idle_trial = idle_trial
                self.io.log(f"P3 MAXTry={self.p3_max_try}: trial SL{self._sl} "
                            f"from SL{trial_from}, seq={self._inflight.seq}")
            if (cs_index == CS_CYCLE_TOG
                    and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3):
                self._p3_tx_gear_command = cs_index
                self._cs6_held = 0

    @property
    def terminal_pending(self) -> bool:
        """Terminal intent, including the interval before QRT can be keyed.

        A pending goodbye can still have CONNECTED state while its packet is
        waiting for a slot. Role reversal and ordinary receive deadlines do
        not end a link and are deliberately absent from this predicate.
        """
        return (self._qrt_pending or self._rx_close_pending
                or self._terminal_confirm_pending
                or self._disconnect_ticks is not None
                or self.state == State.DISCONNECTING)

    @_owner_operation
    def on_rx_grant(self) -> None:
        """The peer commanded a waveform (`ptc.PtcHost._take_grant`).

        IT ACKNOWLEDGES THE ANNOUNCEMENT IT ARRIVES BEHIND. The grant lands
        where the codeword answering our packet would, and pactor3.md §17.1
        reads that slot literally -- "it acknowledges that packet, and the
        granted station's very next burst is PACTOR-3"; pactor1-control-
        signals.md §3 says the same. So the packet in flight is settled here,
        exactly as an acknowledgement settles it, however many times the peer
        asked for it first.

        AND NOTHING CROSSES INTO THE NEW WAVEFORM WITH IT. Neither reference
        caller carries its PACTOR-1 announcement into PACTOR-3. W4DNA announced
        `1w4dna\\r` in PACTOR-1 and put five fresh bytes, `Q-6.0`, in its first
        PACTOR-3 field (7101k_234600, 21.185 s), filling it exactly; DL6MAA keyed
        six template-filled packets after its entry -- acknowledged, with the
        gateway taking the turn on the first of them -- and only then loaded a
        field (PIII_Complete_1, 9.113 to 16.613 s). Requeued, ours put `1w9ss`,
        `1w9ssj\\r` cut mid-callsign at the speed-level-1 field, in the first
        PACTOR-3 field and left `j\\r` to lead the login a turn later
        (`peer-cedes-the-turn-with-a-bit6-packet` recorded stale `1w9` bytes
        leading one). What follows the entry now is idle packets until the host
        writes -- which is the state the reference peer breaks in on.

        THE RESIDUE IS THE ONE THE GRANT ITSELF LEAVES: if the peer never read
        the packet it granted behind, those bytes are gone. In every arm on
        record that packet is the callsign announcement `ptc.PtcHost.
        _answer_link_setup` queues, which the PACTOR-3 phase has no use for, and
        the grant is the only answer PACTOR-1 gives it.

        THE COUNTER DOES NOT GO BACK EITHER. What follows a grant is the entry
        packet, and its counter is the one the PACTOR-1 phase had reached -- 2 in
        both reference sessions, behind that phase's one data packet (pactor3.md,
        "a changeover restarts the counter").
        """
        if self._rx_close_pending:
            return
        self.io.log("rx GRANT")
        self.take_entry()

    def take_entry(self, seq: int | None = None, *, upgraded: bool = False,
                   confirmed: bool = False) -> None:
        """Move the link and key the entry packet: `on_rx_grant`, and the
        P2 bridge's confirmed grant, whose entry is packet `seq` with no
        PACTOR-1 packet in front of it.
        A confirmed waveform can carry queued data immediately."""
        self._entry_on_grant = seq is None
        if seq is not None:
            self._next_seq = seq
        self._peer_answered()
        self.note_peer_answering()
        # UNREACHABLE, and the guards that make it so are the caller's:
        # `ptc.PtcHost._take_grant` clears `_ruled_out` immediately above this
        # and gates on PACTOR-1, ISS and CONNECTED, so `upgrade`'s target loop
        # always finds one. Returning here would consume the peer's answer
        # without marking the cycle answered, and the tick would then charge a
        # retry against a station that transmitted at zero bit errors.
        if upgraded:
            self._reset_upgrade()
        elif not self._offer_upgrade(payload_waiting=bool(self._outbuf)):
            return
        self._upgrade_granted = not confirmed
        if confirmed:
            self._unanswered_upgrade = None
        self._settle_inflight()
        self._rx_this_cycle = True
        self._stint_tail = False
        self._entry_form_left = ENTRY_FORM_GRANTS
        self._start_next_packet()

    @property
    def _entry_phase(self) -> int:
        """The request phase, XOR counter parity, PACTOR-1 leaves to the entry."""
        return int(getattr(self.io, 'p1_header_reversed', False) is True)

    def _turn_entry_phase(self, granted: bool) -> None:
        """Try the entry's other request phase on a long run of repeated grants.

        It covers a PACTOR-1 packet the peer took under the other header. The
        counter stays: a peer closes on one that skips. Only a grant leaves
        the entry's own phase: after silence the peer may hold the entry, and
        the other phase would read as a packet it has not had. The other phase
        lasts two keyed copies, heard or not, so a fade is not spent on it.
        """
        keyed = 0 if self._inflight is None else self._inflight.sent_at_level
        if self._p3_tx_phase == self._entry_phase:
            self._entry_form_left -= granted
            if self._entry_form_left:
                return
            self._entry_form_from = keyed
        elif 0 <= keyed - self._entry_form_from < ENTRY_OTHER_COPIES:
            return
        self._p3_tx_phase ^= 1
        self._entry_form_left = ENTRY_FORM_GRANTS
        if self._inflight is not None:
            self.io.log("entry still granted -> request bit "
                        f"{self.p3_tx_request(self._inflight.status)}")

    @_owner_operation
    def on_rx_packet(self, sl: int, payload: bytes, status: int, crc_ok: bool,
                     breakin: bool = False,
                     protocol: str | None = None,
                     cycle_long: bool | None = None,
                     repeated_stint: bool = False,
                     packet_phase: float | None = None, *, hold: bool = False,
                     p1_rate_down: bool = False, p1_late: bool = False,
                     p1_baud: int | None = None) -> None:
        """A decoded data packet at the IRS -- or a changeover packet at the ISS.

        `protocol` is what the DECODER read (`rxfront.Event.protocol`), and it is
        a separate argument from `sl` because the two answer different questions:
        the status byte's layout follows the protocol, the gear commands follow
        the level, and a seam may honestly report a PACTOR-1 level for a packet
        that is not PACTOR-1 (`onair._SessionRx._p2_packet`). Unset -- the
        simulated peers, which render no waveform -- the level answers both.

        `packet_phase` is the decoded packet phase in stream seconds; a late
        decode still belongs to that packet's answer slot.

        `cycle_long` is the decoded current-cycle header, when available. It
        must not be filled from the status bit that requests the next cycle.

        `repeated_stint` requires driver evidence: an emitted, unacknowledged
        local P3 CS3 followed by the identical peer CS3 on its previous raster.
        Payload equality alone cannot distinguish this from a genuine reversal.
        """
        if self._entry_local_close or self._terminal_confirm_pending:
            # Data and role requests cannot alter a terminal close's clock.
            return
        p1 = (sl == P1_SPEED_LEVEL if protocol is None
              else protocol == spec.Protocol.PACTOR1)
        if p1 and crc_ok:
            # Standing rule / stock reference facts (12-12) §7: CRC-valid peer
            # packets interrupt MAXErr even when no new host bytes arrive.
            self.note_p1_decoded()
        # Once the peer has closed, only its repeated QRT can replace the
        # final ACK. Other traffic cannot reopen the link or erase that answer.
        if self._rx_close_pending and (
                hold or not (crc_ok and status & spec.STATUS_QRT)
                or (p1 and not self.p1_receive.repeats_goodbye(status & spec.STATUS_SEQ))):
            return
        # A new packet replaces the previous deferred answer. Only an ACK
        # selected for this valid packet can release the recovery barrier.
        self._turn_ack_pending = False
        self._turn_head_wait = False
        self._repeat_pending = None
        if self._receive_opportunity is not None:
            self._receive_opportunity.plain_ack = None
        # A CHANGEOVER PACKET WHILE WE ARE CALLING IS NOT PRESENCE TO SPEND. It is
        # refused as an answer below, for the reason spelled out there -- CS3 is
        # never bare, so a packet headed by one is a link changing hands between
        # two stations that have one -- and `note_peer_heard` still counted it, so
        # a third party's QSO bought back a connect retry and held our call on the
        # frequency longer. The budget exists for undecoded energy that MIGHT be the
        # station we called; a frame this well identified is evidence of the
        # opposite, and on a shared band that is a reason to stop calling sooner.
        if self._mail_cs4_wait is not None:
            # A CRC-valid packet from the peer is the peer holding the air: the
            # field is not keyed over it again, and a QRT ends the wait as
            # unconfirmed. Any other packet is the peer's turn, read as such
            # unless the wait is set to hold.
            if not (crc_ok and protocol in (None, spec.Protocol.PACTOR3)):
                return
            if status & spec.STATUS_QRT:
                self._end_mail_unconfirmed()
                return
            if self.cfg.p3_mail_cs4_breakin == "hold":
                self._mail_cs4_ceded = True
                return
            # A data packet is the same break-in a cycle later, its changeover
            # unread here; either way the packet is then read at the IRS.
            self._mail_cs4_yield("changeover packet" if breakin else "packet")
        if not (breakin and self.state == State.CONNECTING):
            self._peer_answered(valid=crc_ok)
        self._peer_packet_cycle |= crc_ok
        if crc_ok:
            self._handback_changeover = None
        if (crc_ok and self._qrt_peer_acked is not None
                and protocol == spec.Protocol.PACTOR3
                and not status & spec.STATUS_QRT
                and self.qrt_peer_acked(sl, payload, status)):
            if self.role == IRS:
                self._breakin_armed = True
            return
        # A break-in reaches us as the peer's OWN packet, so yielding and reading
        # it are one event and not two. "Empfaengt der TX ein CS3, schaltet er
        # sofort in den RX-Modus und liest das Restpaket vollstaendig ein": there
        # is no cycle in between, and an implementation that yields here and waits
        # for the next one has thrown the packet away.
        if breakin and crc_ok and self.role == ISS and \
                self.state in (State.CONNECTED, State.DISCONNECTING):
            if repeated_stint and protocol == spec.Protocol.PACTOR3 \
                    and self.unconfirmed_breakin:
                self._resume_peer_stint()
            else:
                self._yield_link(acked=True)                # "forces a break-in"
        elif crc_ok and self.entry_pending and self.role == ISS and \
                self.state in (State.CONNECTED, State.DISCONNECTING):
            # AND THE ENTRY PACKET'S ANSWER IS THE PEER TRANSMITTING, whatever
            # part of it we caught. The reference answers a good entry packet
            # with a CS3-headed packet and then a full data packet in the other
            # direction; the head is twenty symbols at the front of an 0.81 s
            # burst and the data packet behind it is the whole cycle, so the
            # branch above is the half of that answer a receiver is least likely
            # to hold. Without this the other half fell through to the discard
            # below -- a station that had just proved it could read our waveform,
            # graded on our own role and thrown away, with the entry packet keyed
            # again over its greeting until the retry budget ended the link.
            #
            # Only while `entry_pending` stands, and that is what keeps it narrow.
            # A data packet arriving at an ISS is otherwise the stranded-ISS
            # signature, which `_on_nak` spends against a budget rather than
            # acting on -- there the peer may be a station that never agreed to
            # anything. Here we asked one question in the previous slot, and an
            # IRS that answers it by sending a packet has both acquired the
            # waveform and taken the channel.
            self._yield_link(acked=True)
        # A CRC-valid frame from the peer while we are still CONNECTING is
        # unforgeable proof the link came up and the peer has taken the ISS role --
        # e.g. a Winlink RMS answering a connect by sending its greeting first.
        # This is the robust confirm: off-air measurement shows a real answer is
        # CRC'd frames on the header tones, not the bare CS_ACK that on_rx_cs waits
        # for, and the CS decoder is not discriminative at real SNR (a 20-bit
        # codeword lands within a few bits of noise). We become the IRS and ack.
        # NOT A CHANGEOVER PACKET, THOUGH. CS3 is never bare and a packet headed
        # by one is the first packet of a link changing hands -- a link that
        # already exists, between two stations neither of which can be answering
        # a call we have not had an answer to. It is the same reading `ptc`
        # gives a bare CS3 arriving in this phase: an exchange we have walked in
        # on. A peer answering OUR call sends an ordinary first packet.
        if self.state == State.CONNECTING and self.role == ISS and crc_ok \
                and not breakin and not self.robust_setup:
            self.io.log("peer answered with a CRC-valid frame -> link up (IRS)")
            self.role = IRS
            self._enter_connected()
        if (crc_ok and not hold and status & spec.STATUS_QRT and self._stint_tail
                and self.role == ISS and self.unconfirmed_breakin
                and protocol == spec.Protocol.PACTOR2
                and status & spec.STATUS_SEQ == self._expected_seq):
            # The peer closed before it heard our CS3. Its QRT gives
            # no credit for any payload on the crossed changeover.
            self.role = IRS
        if self.state not in (State.CONNECTED, State.DISCONNECTING) or self.role != IRS:
            # THE STRANDED ISS, AND THE ONLY THING THAT EVIDENCES IT. A data
            # packet is what an ISS transmits and an IRS never does, so a
            # CRC-valid one arriving while this end also holds the sending role
            # is the peer saying it has the channel -- the lost turnaround
            # `_on_nak`'s yield exists to break, and the discard on the line
            # above is the deafness itself. Recorded rather than acted on: the
            # yield belongs to the budget, not to one frame.
            #
            # AND NOT A PACKET WITH BIT 6 STANDING, WHICH SAYS THE OPPOSITE. An
            # ISS that has run out of things to say holds a changeover request up
            # on idle packets until our changeover packet arrives, so a peer
            # repeating one while we hold the sending role is a peer that has NOT
            # read the break-in we already sent it. Graded as the strand, it
            # yields the channel back to the station asking us to take it, and
            # the peer asks again. MEASURED, WS8EOC 3596500 kHz 2026-08-29: the
            # gateway took the link, sent one empty packet with bit 6 up, and
            # this end broke in, yielded on the strand, broke in again and
            # yielded again -- sixteen empty 0.96 s packets keyed over a station
            # that was waiting for one.
            #
            # AND THE TAIL OF THE STINT WE JUST TOOK IS NOT THE STRAND AT ALL,
            # it is the last packet of the direction that has only this instant
            # closed. `_take_link` flips the role a whole cycle before the peer
            # can read the CS3 that announces it, so a peer with one more packet
            # already cut keys it into a station that has stopped being its IRS
            # -- and then reads the changeover packet, which arrives in that
            # packet's acknowledgement slot and IS its acknowledgement
            # (`_yield_link(acked=True)` is our own side of the same rule). The
            # field was settled at the far end and dropped here: acknowledged
            # bytes that never reached the host, once per turnaround, on a link
            # that turns around every few lines of a Winlink exchange.
            #
            # The counter is what tells the two apart, and it tells them apart
            # exactly. `_take_link` leaves the receive stream where the ended
            # stint left it, so the tail packet carries the number this end is
            # still waiting for; a repeat of it does not, and neither does a
            # station that has renumbered under a changeover of its own.
            if crc_ok and self.role == ISS \
                    and self.state in (State.CONNECTED, State.DISCONNECTING):
                if (self.p3_peer_receive_owned and self._receive_opportunity is not None
                        and (protocol or getattr(self.io, 'protocol', None)) == spec.Protocol.PACTOR3):
                    self._receive_opportunity.crc = True
                self._peer_frame_cycle = True
                tail = (self._stint_tail
                        and (status & spec.STATUS_SEQ) == self._expected_seq)
                if status & spec.STATUS_CHANGEOVER:
                    p3 = ((protocol or getattr(self.io, "protocol", None))
                          == spec.Protocol.PACTOR3)
                    # An empty standing request behind a host break-in still
                    # suppresses hand-back until REQ, but cannot shorten the
                    # CRC-free lifetime as a data-bearing grant does.
                    if not p3:
                        self._peer_wants_us_sending = True
                    elif status & spec.STATUS_QRT or self._qrt_pending:
                        self._peer_wants_us_sending = False
                        self._p3_data_turn_grant = False
                    elif payload or status != self._p3_empty_turn_grant:
                        self._peer_wants_us_sending = True
                        self._p3_empty_turn_grant = None
                        if payload:
                            self._p3_data_turn_grant = True
                            self._peer_asked_for_channel = False
                else:
                    self._peer_asked_for_channel = True
                if tail:
                    self._accept_field(sl, payload, status, protocol, breakin)
                    if p1:
                        qrt = bool(status & spec.STATUS_QRT)
                        self.p1_receive.accept(self.rx_seq, final=qrt)
                        if qrt:
                            if self._inflight is not None or self._outbuf:
                                self.retain_unconfirmed("peer QRT crossed our P1 changeover")
                            self.role = IRS
                            return self._answer_p1_goodbye(status)
                elif (protocol != spec.Protocol.PACTOR3
                        and status & spec.STATUS_CHANGEOVER and self.unconfirmed_breakin
                        and not status & spec.STATUS_QRT):
                    # The previous counter still needs our changeover as its ACK.
                    if self._rx_seen and status & spec.STATUS_SEQ == self.rx_seq:
                        return
                    # P3's standing request is not an acknowledgement of our
                    # CS3 payload. WS8EOC 0919-2325 repeated the same 0x40
                    # ordinary packet on its old raster; accepting it here
                    # discarded the unacknowledged ;FW and started counter 1
                    # over the peer's transmission. Keep P3's counter-zero
                    # changeover pending until its actual control answer.
                    # The following legacy interpretation remains for P1/P2.
                    self._stint_tail = False
                    self._rx_this_cycle = True
                    self._peer_wants_us_sending = False
                    self.io.log("the peer is asking for the channel behind our "
                                "changeover -> take the turn and key the data "
                                "it is waiting for")
                    if not p1 or self._inflight.sent_sl is not None:
                        self._on_ack()
            return
        # ONE ACK A TURN, to the packet that opened it (`_give_link`,
        # `_resume_peer_stint`). A packet after it is acknowledged by the CS3 of
        # the QRT we owe, as a stock IRS takes the link once it has ACKed a turn.
        # Owed again on every new packet, the ACK held the QRT off for as long as
        # the peer kept sending: WS8EOC 11-07 17:44Z sent an empty 0x01 and its
        # 0x42 invitation, drew two ACKs, and the goodbye ran out unkeyed.
        if crc_ok and self._turn_ack_owed and self._qrt_pending and not self._outbuf:
            self._qrt_peer_packet = (sl, status, payload)
        # Past this point every path answers -- ACK, or NAK for a bad CRC or a
        # sequence gap, or the changeover packet on the tick when a break-in is
        # pending. Recording it here rather than beside each send is what keeps the
        # cycle tick from sending a SECOND control signal on top of it; the IRS
        # emits exactly one.
        self._rx_this_cycle = True
        p3 = ((protocol if protocol is not None else getattr(self.io, "protocol", None))
              == spec.Protocol.PACTOR3)
        request = self._p3_irs.request if p3 else None
        if p3 and request is None and self._p3_cs4_failures:
            request = self._p3_irs.last_failed_request
        trial = (p3 and request is not None and sl > request.origin
                 and self._p3_crc_follows_request(request))
        if p3 and request is None and self._p3_climb_from is not None:
            trial = sl > self._p3_climb_from
        if trial:
            # A bad trial CRC still proves the peer tried the requested level.
            self._p3_climb_tried = True
        if not crc_ok:
            opportunity = self._receive_opportunity
            if not p3 or opportunity is None:
                self._clean_run = 0
            if not p3 or opportunity is None or not opportunity.gear_error_counted:
                self._unrepaired += 1
            # P3 must reach MAXDown before a two-error legacy guard ends it.
            # Its existing link timeout remains independent and configurable.
            limit = self.air_error_limit if p3 else UNREPAIRED_BUDGET
            exceeded = (self._charge_host_air_error()
                        if self.cfg.host_error_limit is not None
                        else self._unrepaired > limit)
            # Standing rule: a failed P1 CRC is not permission to close;
            # stock reference facts (12-12) §7 requires the 70-cycle link-loss limit.
            if exceeded and (not p1 or self.p1_link_lost):
                self.io.log(f"{self._unrepaired} packets arrived and would not "
                            f"decode -> saying goodbye")
                self.on_host_disconnect(local=False)
                if not (p1 and getattr(self.io, "p1_reject_pending", False) is True):
                    return
            answer = CS_NAK
            if p3:
                answer = self._p3_error_reply(sl if not breakin else 1)
            emitted = self.io.send_cs(answer)
            if (p3 and answer == CS_NAK and emitted != REFUSED
                    and not getattr(self.io, "defer_rx_close", lambda: False)()):
                self.on_cs_emitted(answer)
            return
        opportunity = self._receive_opportunity
        late = False
        if p3:
            late = self._p3_note_crc(packet_phase, sl, data=not breakin)
        else:
            self._p3_rx_errors = 0
            self._p3_rx_sl = None
        if opportunity is not None:
            opportunity.silence_before_crc = max(
                opportunity.silence_before_crc or 0, self._silent_cycles)
        if not late:
            self._silent_cycles = 0
        if opportunity is None:
            self._dark_windows = 0
            self._p3_crc_wait_ticks = 0
        elif not p3:
            opportunity.crc = True
        confirmed = asked = False
        if cycle_long is not None and not breakin and sl != P1_SPEED_LEVEL:
            confirmed = self._cycle_request == bool(cycle_long)
            asked = (p3 and self._cycle_command_emitted and not confirmed
                     and self._cycle_request is not None)
            self.observe_peer_cycle(cycle_long)
        self._recovering = False                 # the peer is talking; link is sane
        self._unrepaired = 0                     # a packet read is the repair asked for
        self._peer_receiving = 0                 # ...and a packet is the peer SENDING
        self.caller_unread = False
        seq = status & spec.STATUS_SEQ
        if hold:
            rejected = self.p1_receive.rejected
            if rejected is None or rejected.held_counter is None:
                self.p1_receive.rejected = RejectedBlock(seq)
            self._rx_held = True
            self._breakin_armed = False
            return self.io.send_cs(CS_REQUEST)
        if p3:
            if seq != 0 or not breakin:
                self._p3_changeover_id = None
            elif self._p3_changeover_id is None:
                # Counter zero and the same body can recur in a new turn;
                # its three-copy budget must not inherit the previous turn.
                self._p3_changeover_id = object()
        # THE ONLY COUNTER THAT IS NOT NEW IS THE ONE THIS END JUST TOOK.
        # Stop-and-wait cannot skip a number: the ISS holds its packet until
        # something answers it, so the two values a working link can put on the
        # air are the one we are waiting for and the one before it. A third value
        # is not a gap -- there is no packet in between for it to be a gap around
        # -- it is a peer that has renumbered, and every changeover renumbers.
        #
        # MEASURED, DL6MAA. Its speed-level-1 entry packet carries counter 2 and
        # the train behind it runs 1, 1, 2, 3, 0: the IRS broke in between the
        # two, so the entry packet is the last of the caller's PACTOR-1 numbering
        # and the train is the first of the numbering the changeover started.
        # Graded as a gap, the greeting that follows the entry packet -- 212
        # bytes, and the only field in `ref_occ15_pactor3.wav` carrying
        # characters -- was answered "send that again" and never delivered.
        # A peer can re-cut the same counter across a waveform change.
        new_packet = not self._rx_seen or seq != self.rx_seq
        if p1_late and p1 and new_packet and not breakin and not status & spec.STATUS_QRT:
            # The held word refused this cut. Leave the current slot unanswered.
            self._rx_this_cycle = False
            if self._rx_lent is None:
                self._lend_field(sl, payload, status, protocol, seq)
            return
        if p3 and not breakin:
            refused = (late and not status & (spec.STATUS_CHANGEOVER | spec.STATUS_QRT)
                       and self._p3_recut_owed(sl, seq))
            if refused:
                down = self._p3_irs.down
                if down is not None and down.word == CS_NAK:
                    down.cycle_pending |= bool(status & spec.STATUS_LONG_CYCLE) != self._cycle_long
                if new_packet and self._rx_lent is None:
                    self._lend_field(sl, payload, status, protocol, seq)
                return
            if new_packet and self._rx_lent is not None:
                self._settle_lent(sl, payload, status, protocol, seq)
        if p3:
            self._p3_observe_reception(sl, new_packet, breakin=breakin, late=late,
                counter=seq, traffic=new_packet and bool(payload) and not breakin
                and not status & (spec.STATUS_CHANGEOVER | spec.STATUS_QRT))
        gap = (p3 and new_packet and self._rx_seen
               and seq == (self._expected_seq + 1) % SEQ_MOD)
        if gap and self.cfg.p3_counter_gap == "accept" and (
                status & spec.STATUS_CHANGEOVER or self._gap_requested == seq):
            # BUT THE ISS HAS ALREADY LET THE MISSING PACKET GO: it advanced on
            # an answer it read as ours, and stop-and-wait keeps nothing behind
            # it, so holding asks for a packet that no longer exists. K4MSU
            # 2026-11-14 15:18Z lost seq 2 to fading, then repeated seq 3, an
            # empty 0x43 invitation, for as long as it was held.
            lost = self._expected_seq
            self.io.log(f"!! P3 seq {lost} lost: counter {seq} after last read "
                        f"counter {self.rx_seq}, "
                        f"the peer has moved past it -> taking {seq}; "
                        f"{lost}'s bytes are gone")
            self.counters_lost += 1
        elif gap:
            # ONE PAST THE COUNTER WE WAIT FOR is a packet the peer counts as
            # delivered and we never read: stop-and-wait advances one number
            # per acknowledgement it believes. WS8EOC 0924-0048: counter 3 went
            # unread in a CS6 window, 0 arrived behind 2, and the banner reached
            # the host as `RMS Trimode 1remaining with`. Held, never delivered
            # out of order. Two past is the renumbering above (DL6MAA's entry
            # at 2, its train at 1), and stays new.
            self.io.log(f"P3 counter {seq} after {self.rx_seq}: {self._expected_seq} "
                        f"was never read -> not delivered, holding the "
                        f"acknowledgement")
            self._rx_held = True
            self._gap_requested = seq
            emitted = self.io.send_cs(CS_REQUEST)
            if (emitted != REFUSED
                    and not getattr(self.io, "defer_rx_close", lambda: False)()):
                self.on_cs_emitted(CS_REQUEST)
            return
        qrt = bool(status & spec.STATUS_QRT)
        if qrt and not p1 and (called := pactor1.qrt_address(payload, strict_fill=True)):
            self.io.log(f"QRT addressed to {called}")
            payload = b""
        if new_packet:
            self._accept_field(sl, payload, status, protocol, breakin)
        elif not (p1 and qrt):
            data_type = self._data_type(sl, status, protocol)
            if p1 and self._last_p1_rx_chars is not None:
                fresh = self._note_p1_recut(payload, data_type, rate_down=p1_rate_down)
            else:
                fresh = self._note_recut(payload, data_type)
            self._narrate_rx(sl, payload, status, protocol, breakin, fresh, recut=bool(fresh), repeat=not fresh)
        else:
            self._narrate_rx(sl, payload, status, protocol, breakin, b"", repeat=True)
        if p3 and not late:
            wire = self._p3_irs.wire_trial
            if breakin or status & (spec.STATUS_CHANGEOVER | spec.STATUS_QRT):
                self._p3_irs.wire_trial = None
            # A current copy of the trial's packet settles it even when an
            # earlier copy's late CRC already took the counter: K4MSU-80
            # 12-19 02:13Z otherwise rejected an SL2 packet it held.
            elif (wire is not None and (new_packet or seq != wire.counter)
                  and (packet_phase is None or wire.phase is None
                       or packet_phase > wire.phase + .05)):
                repair = (wire.failure_recorded and not wire.reply_emitted
                          and self._receive_opportunity is not None
                          and wire.failed_opportunity == self._receive_opportunity.token)
                if wire.reply is None or repair:
                    if wire.failure_recorded:
                        # A current CRC can repair settlement until the reject
                        # actually keys. A higher CRC may already have cleared
                        # acquisition failures in _p3_observe_reception.
                        if self._p3_irs.last_failed_request is not wire.acquisition:
                            self._p3_cs4_failures = max(0, self._p3_cs4_failures - 1)
                        wire.failure_recorded = False
                        wire.failed_opportunity = None
                    wire.reply, wire.counter = wire.saved, seq
                else:
                    self._p3_irs.wire_trial = None
        if p1:
            first_recut = self.p1_receive.rejected is not None
            self.p1_receive.accept(seq, final=qrt, new_100=new_packet and p1_baud == 100)
            if qrt:
                return self._answer_p1_goodbye(status)
            accepted = getattr(self.io, "p1_packet_accepted", None)
            if accepted is not None:
                accepted(status, breakin=breakin, first_recut=first_recut)
        if self._qrt_turn_wait and not qrt:
            if not breakin:
                self._qrt_turn_acked = None
                if not payload or status & spec.STATUS_CHANGEOVER:
                    # Answer a bare P1 idle once. CS3 in its answer slot
                    # would cross a QRT already replacing that idle.
                    self._qrt_turn_wait = int(p1 and not status & spec.STATUS_CHANGEOVER)
            elif (self._qrt_pending and self._qrt_turn_acked is not None
                  and self._qrt_turn_acked != (status, payload)):
                # An unchanged CS3 may just have missed our ACK.
                self._qrt_reclaim = True
                self._qrt_turn_wait = 0
        if p3 and new_packet and not breakin and not payload:
            self._note_empty_turn(status)
        if p3:
            # K4MSU 1126 9752a10c's data-bearing grant went silent after our
            # hand-back, so its opening must keep keying. Empty grants still
            # need the fallback: WS8EOC 1114 d1fcd58a advanced 0x42 -> 0x43
            # after our ACK, then granted 0x40 and acknowledged the opening.
            # A later packet can replace the grant before a refused take;
            # a peer opening belongs to a different turn altogether.
            self._peer_wants_us_sending = bool(
                payload and not breakin and status & spec.STATUS_CHANGEOVER
                and not status & spec.STATUS_QRT and not self._qrt_pending)
            self._p3_data_turn_grant = self._peer_wants_us_sending
            if self._p3_data_turn_grant:
                self._peer_asked_for_channel = False
            self._p3_empty_turn_grant = (
                status if not payload and not breakin
                and status & spec.STATUS_CHANGEOVER
                and not status & spec.STATUS_QRT and not self._qrt_pending
                else None)
        if new_packet:
            self._held_invitations = (
                self._held_invitations + 1
                if status & spec.STATUS_CHANGEOVER and not payload and not breakin
                else 0)
        # NOT FROM A CHANGEOVER PACKET'S OWN STATUS BYTE. That packet is the peer
        # taking the channel; a request to hand it straight back cannot also be
        # what it carries, and acting on one keys a break-in into the burst we
        # just yielded to. Only a host request can arm one in the cycle after a
        # yield.
        if status & spec.STATUS_CHANGEOVER and not status & spec.STATUS_QRT \
                and not breakin:
            # An invitation, not a transfer. The link changes hands only through
            # the CS3-headed packet (module header, MEASURED), and that packet is
            # ours to send: the flags below hand it to the cycle tick, which
            # resets the counter and takes the link -- the same machinery a host
            # break-in uses. Flipping the role here, with no break-in on the air,
            # left the peer transmitting to a station that had silently stopped
            # acknowledging. Read for a duplicate too, and idempotently: the peer
            # holds its request up on every packet until we act on it.
            #
            # AND IT IS ANSWERED IN THE CYCLE IT ARRIVED IN. This used to pend
            # only, so the break-in waited for the NEXT packet that decoded --
            # and a peer that has asked for the channel back may have nothing
            # more to send. `PIII_Complete_1` is that case exactly: the station
            # that took the link after the entry packet keys one 212-byte
            # greeting with bit 6 standing, is answered by the caller's own CS3
            # in the very next turnaround, and transmits nothing in between. Held
            # for a second packet, this end answers CS2 into a channel the peer
            # is waiting to be handed and the link dies on the silence budget.
            #
            # BUT NOT EMPTY UNDER AN ATTACHED APPLICATION. Its turn discipline
            # (`ptc.PtcHost.app_turns`) hands over every turn it has nothing
            # for, so an empty take comes straight back with our own bit 6 on
            # it, and a peer that treats the invitation the same way hands it
            # back again. WS8EOC 80 m 2026-09-24 03:47Z: after our body both
            # ends had nothing, and the link turned round empty every few
            # cycles for five minutes. The peer asks on every packet it keys,
            # so the first one after the application writes still arms the
            # break-in. A hostmode client keeps the stock take: its %O as ISS
            # reverses the link whatever the far end holds. Not at PDUPLEX 1:
            # there this end hands an empty turn straight back by itself, the
            # same loop with no application in it. One take is spent once per
            # stall: VE3KPG 80 m 2026-11-27 06:08Z kept granting us empty turns
            # while its B2 end owed the next line, so the third empty lap keys
            # an empty opening and hands the turn straight back.
            #
            # PACTOR-1 AND -2 TAKE IT ONCE A STALL under an application. An SCS
            # gateway that broke in with nothing holds bit 6 up on empty packets
            # and queues its answer behind that request: W6IDS 80 m 2026-12-08
            # 07:41Z sent ~100 of them while our client waited for its FS, and
            # broke back in with `FS Y` within a cycle of our own break-in. The
            # stock client took KB5LZK's empty invitations on 09-11 and moved
            # mail. A second take with nothing delivered in between is the
            # ping-pong above, so it waits for a field or our own data.
            #
            # BEFORE THE GREETING ONLY WHEN THE PEER INSISTS. WS8EOC's empty
            # break-in raises bit 6 on one packet in three or four and its banner
            # follows untaken (80 m 2026-12-07 18:23Z, 2026-12-09 02:52Z). W6IDS
            # 3598.5 kHz raised it on every new counter from 2 on and held its
            # banner behind it for two minutes, P1 at 03:00Z and P2 at 02:49Z
            # on 2026-12-09, against a greeting gate that never let us take.
            link = protocol or getattr(self.io, "protocol", None)
            take_link = p1 or link == spec.Protocol.PACTOR2
            app = getattr(self.io, "app", None)
            empty_take = (take_link and app is not None and not self._empty_take_spent
                          and (getattr(self.io, "app_breakin_allowed", True)
                               or self._held_invitations >= 2))
            empty_turn = getattr(app, "on_empty_turn", None)
            if (p3 and new_packet and not payload and not self._buffer_raw
                    and empty_turn is not None):
                empty_turn()
            if (self._outbuf or self._qrt_pending
                    or self._empty_turn_pending or empty_take
                    or app is None and not getattr(self.io, "pduplex", False)):
                self._breakin_invited |= not self._breakin_pending
                self._breakin_pending = True
        # AND NOT WHEN THE PACKET SAYS QRT. A changeover is something to do with
        # a link and bit 7 is the end of one, so the goodbye is answered here
        # even with a break-in standing -- from the host, or from bit 6 on the
        # peer's previous packet. Ranked the other way, the peer's sign-off got
        # no acknowledgement, this end took a link the far end had left, and with
        # no QRT of its own pending it held the channel with idle packets until
        # the retry budget expired.
        if (self._breakin_pending and not self._turn_ack_owed
                and not status & spec.STATUS_QRT
                and not getattr(self.io, "robust_entry_due", lambda: False)()
                and (not self._qrt_pending or self._qrt_placement_ready())):
            # The changeover packet goes out instead, on the tick -- and THIS
            # packet decoding is what licenses it. "The IRS sends it after a
            # correctly received packet": the CS3 replaces this cycle's
            # acknowledgement, so the peer reads it AS one and settles the
            # packet it was holding. Break in behind a failed packet and the
            # peer marks undelivered bytes delivered -- payload loss.
            self._breakin_armed = True
            self._breakin_packet = sl, status
            return
        # A repeat proves reception, but not forward progress: its ACK may
        # never have reached the peer. The shortened changeover field is also
        # not evidence for the traffic ladder. WS8EOC's repeated three-byte
        # RMS changeover otherwise requested SL2 every few lost ACKs.
        wire = self._p3_irs.wire_trial if p3 else None
        wire_ack = (wire is not None and new_packet and wire.reply is not None
                    and not wire.failure_recorded and wire.counter == seq and not late)
        answer = CS_ACK if self._turn_ack_owed else self._answer_cs(
            sl, status, breakin=breakin, new_packet=new_packet, confirmed=confirmed,
            refused=asked and not new_packet, trial=trial or wire_ack,
            behind_cs6=confirmed or asked,
            traffic=bool(payload) and new_packet and not breakin
            and not (p3 and status & spec.STATUS_CHANGEOVER))
        if wire_ack:
            answer = CS_ACK
        if self._qrt_keyed is None and self._qrt_peer_packet is None:
            answer = self._repeat_gear_cs(sl, status, answer, breakin=breakin)
        if (p3 and self._p3_irs.ack_run is not None and answer == CS_ACK
                and not breakin and not qrt
                and opportunity is not None and packet_phase is not None
                and opportunity.current_crc is (not late) and wire is None):
            st = self._p3_irs
            opportunity.late_ack = late
            word = (seq & 1) ^ st.ack_phase
            # CS5 cannot advance the ISS, so the copy behind it is still present.
            if late and getattr(self, '_p3_memory_cs', None) != CS_NAK:
                opportunity.plain_ack = CS_NAK if abs(st.ack_run) == 3 else word
            elif st.ack_run == 3 or st.ack_run < 0:
                opportunity.plain_ack = 1 - st.ordinary_word
            else:
                opportunity.plain_ack = word
        if (breakin and protocol == spec.Protocol.PACTOR3
                and not status & spec.STATUS_QRT and not self._turn_ack_owed):
            policy = getattr(self.io, "p3_changeover_answer", "auto")
            grade = getattr(self.io, "p3_changeover_grade", None)
            if policy == "auto" and self.cfg.speed_up != 'auto':
                policy = 'cs1'
            elif policy == "auto" and grade is not None:
                level = min(spec.changeover_answer_level(grade), self.cfg.max_sl)
                policy = 'cs5' if level >= 5 else 'cs4' if level >= 3 else 'cs1'
                self.io.log(f"P3 changeover grade {grade:.1f} deg -> {policy.upper()}")
            elif policy == "auto":
                # WHY: stock reference facts (12-12) section 5.5; P3EFF-1217 Kiwi
                # seg-0049 RMS opens SL3 behind CS4. Without a waveform to
                # grade, prior sustained DATA is the channel evidence.
                policy = 'cs4' if self._p3_irs.qualified_level >= 2 else 'cs1'
            if policy == "cs5-every":
                answer = CS_NAK
                self.io.log("experimental P3 changeover reply -> CS5")
            elif policy in ("cs4", "cs5") and seq == 0 and self.role == IRS:
                choose = getattr(getattr(self.io, "peer", None),
                                 "choose_changeover_answer", None)
                if choose is not None:
                    answer = choose(self._p3_changeover_id, policy, answer, packet_phase)
        return self._send_packet_reply(answer, status, changeover=(status, payload) if breakin else None)

    def _send_packet_reply(self, answer, status, *, changeover=None):
        self._turn_ack_pending = self._turn_ack_owed
        self._turn_ack_cycle = self._turn_ack_owed
        emitted = self.io.send_cs(answer)
        if not self._qrt_turn_wait or answer != CS_ACK:
            changeover = None
        return self._packet_reply_sent(emitted, answer, status, changeover=changeover)

    def _answer_p1_goodbye(self, status: int):
        self._breakin_armed = False
        self._rx_this_cycle = self._rx_close_pending = True
        return self._packet_reply_sent(self.io.send_cs(CS_ACK), CS_ACK, status,
                                       p1_goodbye=True)

    def _packet_reply_sent(self, emitted, answer, status, *, p1_goodbye=False, changeover=None):
        if (p1_goodbye or changeover is not None) and isinstance(emitted, Completion):
            turn = self.p1_receive

            def finish_reply(result):
                if self.p1_receive is turn and (
                        self._rx_close_pending if p1_goodbye else self._qrt_turn_wait):
                    self._packet_reply_sent(result, answer, status, changeover=changeover)

            return then(emitted, finish_reply)
        keyed = emitted not in (REFUSED, UNKEYED)
        if not keyed:
            self._turn_ack_pending = False
            self._repeat_pending = None
        deferred = getattr(self.io, "defer_rx_close", lambda: False)()
        if status & spec.STATUS_QRT:
            self._rx_close_pending = True
            if deferred or not keyed:
                self._to(State.DISCONNECTING)
                return
        if keyed and not deferred:
            if changeover is not None:
                self._qrt_turn_acked = changeover
            if answer == CS_SPEED_UP and self._ladder is P2_LADDER:
                # CS4 used this answer slot. A closing changeover needs the
                # next packet to tell which level the peer actually took.
                self._turn_ack_cycle = True
            if answer == CS_CYCLE_TOG and self._ladder is P2_LADDER:
                self.cycle_long = bool(status & spec.STATUS_LONG_CYCLE)
                self.io.log("granting the PACTOR-2 cycle-length change -> "
                            f"{'LONG 3.75 s' if self.cycle_long else 'short 1.25 s'}")
            if getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR3:
                receipt = getattr(self.io, 'p3_control_receipt', None)
                if receipt is not None:
                    answer = receipt(answer)
            self.on_cs_emitted(answer)

    def _reset_empty_turn_recovery(self, *, queued: bool = False) -> None:
        # Host break-in and QRT requests share these flags, but clear
        # _breakin_invited when they take ownership of the pending take.
        if (self._empty_turn_pending and not queued
                and self._breakin_invited and not self._qrt_pending):
            self._breakin_pending = self._breakin_armed = self._breakin_invited = False
        self._empty_turn_laps = self._empty_turn_position = 0
        self._empty_turn_seq = self._empty_turn_grant_position = None
        self._empty_turn_pending = False
        self._empty_turn_active = None
        for packet in (self._inflight, self._handback_changeover,
                       self._p3_unsettled, self._cs6_restored,
                       self._mail_cs4_candidate, self._qrt_keyed, self._goodbye_over):
            if packet is not None:
                packet.empty_turn_recovery = False
        if queued:
            # Local work cancels the empty take, but cannot prove that the
            # peer's B2 wait progressed or buy a second recovery attempt.
            return
        self._empty_turn_spent = False
        self._empty_turn_warned = False
        self._empty_turn_last_result = None
        self._empty_turn_stall_reason = None

    def _empty_turn_ready(self) -> bool:
        from .p3progress import MailProgress

        app = getattr(self.io, 'app', None)
        if (self.state != State.CONNECTED or self.role != IRS
                or getattr(self.io, 'protocol', None) != spec.Protocol.PACTOR3
                or not getattr(app, 'empty_turn_recovery_ready', False)
                or self._breakin_pending and not self._breakin_invited
                or self._outbuf or self._buffer_raw or self._qrt_pending
                or self._rx_close_pending or self._p3_app_failed
                or self.tx_acked_bytes + self.tx_retired_setup_bytes < self.tx_queued_bytes
                or self._inflight is not None and self._inflight.payload
                or self._p3_unsettled is not None and self._p3_unsettled.payload):
            return False
        progress = getattr(app, 'progress', None)
        if (not isinstance(progress, MailProgress)
                or progress.client is not app or progress.transport is not self):
            return False
        snapshot = progress.check()
        return not snapshot.expired and snapshot.deadline is not None

    def _empty_turn_result(self, result: str) -> None:
        # Repeated placement refusals are one outcome, but cannot hide a
        # later keyed attempt: only emission spends the rung.
        if self._empty_turn_last_result != result:
            self._empty_turn_last_result = result
            self.io.log(f'empty-turn recovery rung 1: {result}')

    def _note_empty_turn(self, status: int) -> None:
        if (self._empty_turn_spent or status & spec.STATUS_QRT
                or not self._empty_turn_ready()):
            return
        seq = status & spec.STATUS_SEQ
        if self._empty_turn_seq is None:
            self._empty_turn_position = seq
        else:
            self._empty_turn_position += (seq - self._empty_turn_seq) % SEQ_MOD
        self._empty_turn_seq = seq
        # Measure a full cycle from the last counted grant, independently of
        # where either grant falls relative to the modulo counter's wrap.
        if (not status & spec.STATUS_CHANGEOVER
                or self._empty_turn_grant_position is not None
                and self._empty_turn_position - self._empty_turn_grant_position < SEQ_MOD):
            return
        self._empty_turn_grant_position = self._empty_turn_position
        self._empty_turn_laps += 1
        if self._empty_turn_laps < 3:
            return
        self._empty_turn_pending = True
        if not self._empty_turn_warned:
            self._empty_turn_warned = True
            stage = getattr(self.io.app, 'empty_turn_recovery_stage', None)
            self._empty_turn_stall_reason = ('peer keeps handing us an empty turn; '
                                            'B2 exchange stalled waiting on the far end')
            self.io.log(self._empty_turn_stall_reason)
            self.io.log(f'empty-turn recovery peer={self.dxcall} '
                        f'generation={self._link_generation} stage={stage} '
                        f'laps={self._empty_turn_laps} watermark={self.tx_queued_bytes} '
                        f'acknowledged={self.tx_acked_bytes}')

    def _accept_field(self, sl: int, payload: bytes, status: int,
                      protocol: str | None, breakin: bool = False) -> None:
        """Take a packet into the receive stream and put its field on the host
        port -- the one place a field is delivered, from either role.

        The status byte's own data-type field says how the payload is coded, and
        the host gets characters, not wire coding: a real peer sends Huffman/PMC
        whenever it shortens the field, and an idle fill -- what an ISS with an
        empty buffer transmits -- decodes to nothing and is not delivered. Our
        own transmit is ASCII_8BIT, with run/supervisor control bytes quoted. Only counters
        this end has not fed reach here, so a memory-ARQ repeat cannot
        double-feed the decoder -- or the supervisor behind it, which is stateful
        across fields on purpose: a block can put its 0x1C at the end of one
        packet and its function code at the start of the next, MEASURED. It spans
        a changeover as readily, so it is reset where the decoder is and nowhere
        else: one link direction is one character stream, however many stints it
        takes.

        WHAT THE PEER HAS ALREADY BEEN GIVEN IS HELD BACK HERE. `_note_recut`
        is where that distance comes from and why it exists.
        """
        p1 = (sl == P1_SPEED_LEVEL if protocol is None
              else protocol == spec.Protocol.PACTOR1)
        if payload:
            self._empty_take_spent = False
        if p1 and status & spec.STATUS_QRT:
            if called := pactor1.qrt_address(payload):
                self.io.log(f"QRT addressed to {called}")
            self._narrate_rx(sl, payload, status, protocol, breakin, b"")
        else:
            data_type = self._data_type(sl, status, protocol)
            if self._is_replay(payload, data_type):
                self.io.log(f"the peer opened its stint with the {len(payload)} "
                            f"bytes it closed the last one with -> acknowledged, "
                            f"not delivered")
                self._narrate_rx(sl, payload, status, protocol, breakin, b"", repeat=True)
            else:
                self._last_rx_decoder = deepcopy(self._rx_decoder)
                chars = self._rx_decoder.feed(
                    payload, data_type, protocol or (spec.Protocol.PACTOR1
                                                     if sl == P1_SPEED_LEVEL else None))
                self._last_rx_decoder.protocol = self._rx_decoder.protocol
                self._last_p1_rx_chars = chars if p1 else None
                self._last_rx_chars = chars
                if p1 and self._rx_lent is not None:
                    self._settle_lent(sl, payload, status, protocol, status & spec.STATUS_SEQ, chars)
                fresh = self._trim_rx_overlap(chars)
                self._narrate_rx(sl, payload, status, protocol, breakin, fresh,
                                 held=len(chars) - len(fresh))
                self._hand_up(fresh)
                self._last_rx_field = (data_type, bytes(payload))
        self._expected_seq = ((status & spec.STATUS_SEQ) + 1) % SEQ_MOD
        self._rx_seen = True
        self._rx_accepted += 1
        # The repeat request is spent once the counter moves: with four counters
        # a stale one would take the next gap at the same number unasked.
        self._gap_requested = None
        self._handbacks = 0

    def _narrate_rx(self, sl, payload, status, protocol, breakin, text, *, recut=False, held=0,
                    repeat=False):
        """What reached the host from this packet, and how many of its characters
        it had already had, for `rx_listener`."""
        if self.rx_listener is None:
            return
        if protocol is None:
            protocol = spec.Protocol.PACTOR1 if sl == P1_SPEED_LEVEL else spec.Protocol.PACTOR3
        if protocol == spec.Protocol.PACTOR1:
            # A P1 field is 7 or 8 bytes at 100 Bd and 18 or 20 at 200.
            speed = f'P1 {100 if len(payload) <= pactor1.DATA_FIELD[100] else 200} Bd'
        else:
            speed = f'P{2 if protocol == spec.Protocol.PACTOR2 else 3} SL{sl}'
        self._tell_rx(breakin=breakin, recut=recut,
                      qrt=bool(status & spec.STATUS_QRT), seq=status & spec.STATUS_SEQ,
                      size=len(payload), speed=speed, text=bytes(text), held=held, repeat=repeat)

    def _tell_rx(self, **record):
        position = self.rx_position()
        self.rx_listener(dict(record, direction='rx', **({} if position is None else {'read_to': position}),
                              **({'encrypted': True} if self.cipher is not None and self.cipher.encrypted else {})))

    def _trim_rx_overlap(self, chars: bytes) -> bytes:
        held = min(self._rx_ahead, len(chars))
        self._rx_ahead -= held
        if held:
            self.io.log(f"{held} of this field's characters reached the host "
                        f"under the peer's previous cut -> not delivered again")
        return chars[held:]

    def _p3_recut_owed(self, sl: int, seq: int) -> bool:
        """Whether a word we keyed already sent this counter back to be re-cut
        lower: the opposite of the saved word against its speed trial, a CS5, or
        the CS1 after two unread copies of a turn's opening."""
        st = self._p3_irs
        wire = st.wire_trial
        if (wire is not None and wire.rejected and wire.counter == self.rx_seq
                and seq == (wire.counter + 1) % SEQ_MOD and sl > wire.origin):
            return True
        down = st.down
        return down is not None and sl > down.target

    def _lend_field(self, sl, payload, status, protocol, seq) -> None:
        """A CRC that arrived after our word refused its packet.

        K4MSU-80 12-18 07:04Z: the SL2 trial `TTE 11751 4323 0\\rF> BF\\r`
        decoded 55 ms after TX169's CS2 had rejected it, and the peer re-cut
        `TTE 1` at SL1 under the same counter. Taking the late field moved the
        counter, so the next held word was CS1 and took that re-cut unread;
        the counter after it carried `1751 `, characters the host had, from a
        boundary nobody had read.

        The characters are the peer's next ones and go to the host now. The
        counter stays where the air left it, so every held word still refuses
        the packet, and the re-cut is placed against them when it is read
        (`_settle_lent`). No answer is owed here: the slot this packet had is
        spent, and the next one belongs to the re-cut.
        """
        data_type = self._data_type(sl, status, protocol)
        chars = deepcopy(self._rx_decoder).feed(payload, data_type, protocol)
        span = max(len(chars), self._rx_ahead)
        fresh = self._trim_rx_overlap(chars)
        self._rx_lent = _LentField(seq, (data_type, bytes(payload)), chars, span)
        self.io.log(f"{protocol} counter {seq} decoded after our word refused it: "
                    f"{len(fresh)} characters handed up, counter held for the "
                    f"peer's re-cut")
        self._narrate_rx(sl, payload, status, protocol, False, fresh,
                         held=len(chars) - len(fresh))
        self._hand_up(fresh)

    def _settle_lent(self, sl, payload, status, protocol, seq, chars=None) -> None:
        """Place the peer's re-cut of a lent field, before it is accepted.

        The re-cut starts where the lent field started, so the host is
        `span` characters past the start of this packet and `_accept_field`
        trims it from there: a prefix delivers nothing and leaves the rest
        owed, as `_note_recut` does for a re-cut of a field taken in time.
        A later counter means the peer took a word for a re-cut never read,
        and its boundary is unknowable; nothing more is delivered rather
        than characters twice or out of place.
        """
        lent, self._rx_lent = self._rx_lent, None
        if seq != lent.seq:
            chars = None
        elif chars is None:
            data_type = self._data_type(sl, status, protocol)
            chars = deepcopy(self._rx_decoder).feed(payload, data_type, protocol)
        if chars is not None and (lent.chars.startswith(chars) or chars.startswith(lent.chars)):
            self._rx_ahead = lent.span
            self.io.log(f"the peer re-cut counter {seq} from {len(lent.chars)} "
                        f"characters to {len(chars)} -> the host is "
                        f"{lent.span - len(chars)} characters ahead of its stream"
                        if len(chars) < lent.span else
                        f"the peer repeated counter {seq} -> its lent characters "
                        f"are delivered")
            return
        self._rx_unplaced = True
        self.counters_lost += 1
        self.io.log(f"!! {protocol} counter {seq} after counter {lent.seq}'s field was "
                    f"handed up unaccepted: its re-cut was never read, so the "
                    f"peer's stream cannot be placed -> no further source delivered")

    def _hand_up(self, chars: bytes) -> None:
        if self._rx_unplaced:
            return
        data = self._rx_si.feed(chars)
        if data:
            self.io.deliver(data)
        for block in self._rx_si.blocks:
            self.io.supervisor(*block)
        self._rx_si.blocks.clear()

    def _data_type(self, sl: int, status: int, protocol: str | None) -> int:
        """How the status byte says this packet's field is coded.

        THE FIELD IS TWO BITS WIDE IN PACTOR-1 AND THREE FROM PACTOR-2 ON, so
        this serves two layouts and the PACKET'S OWN PROTOCOL is what separates
        them. Not `sl`: that is the gear seam, which reports PACTOR-1 for a
        PACTOR-2 frame on purpose, and read as the layout it sent every PMC
        field HB9AK transmitted to the Huffman tree -- `in the ` reaching the
        host as `I  ESdEREV0 G D G D`. The 1990 description gives the Datenmodus
        as bits 2-3 and calls bit 4 unassigned; SCS's own PACTOR-2 figure widens
        it to bits 2-4 for the PMC modes, which PACTOR-1 has no compressor for.
        MEASURED, and both PACTOR-1 stations the corpus can check agree with the
        split: DL6MAA's 200 Bd announcement, status 0x35, is plain Huffman under
        two bits and decompresses to `1dl6maa`, the same nine characters an
        independent decoder reads off that audio, while three bits call it PMC
        German swapped and produce `1DIT)   WS DUNZ0 AN`; W4DNA's 0x31 is ASCII
        `1w4dna` under two and PMC German under three. Bit 4 there belongs to the
        capability declaration bits 4-5 carry -- the thing a modern gateway
        answers with a grant -- and reading it as data mode put a decompressor's
        garbage on the host data port.
        """
        p1 = (sl == P1_SPEED_LEVEL if protocol is None
              else spec.Protocol(protocol) is spec.Protocol.PACTOR1)
        return (status >> 2) & (0b11 if p1 else 0b111)

    def _note_p1_recut(self, payload: bytes, data_type: int, *, rate_down: bool) -> bytes:
        """What a re-cut repeat delivers past the field already taken: b"" for none."""
        last = self._last_p1_rx_chars
        if last is None or (data_type, payload) == self._last_rx_field:
            return b""
        chars = compress.decompress(payload, data_type, spec.Protocol.PACTOR1)
        if not chars and not rate_down:
            return b""
        fresh = b""
        if last.startswith(chars):
            self._rx_ahead += len(last) - len(chars)
        elif chars.startswith(last):
            fresh = self._trim_rx_overlap(chars[len(last):])
            self._hand_up(fresh)
        else:
            return b""
        self._last_p1_rx_chars = chars
        self._last_rx_field = (data_type, bytes(payload))
        return fresh

    def _note_recut(self, payload: bytes, data_type: int) -> bytes:
        """A repeat that re-cuts the field this end has already delivered.

        A SPEED CHANGE REBUILDS THE PACKET IN FLIGHT AT THE NEW FIELD SIZE and
        the counter comes back with it -- `rechunk_inflight` is this end's half
        of that rule, and the peer's half is what the host reads. So the repeat
        of a counter can be a PREFIX of the field taken under it, and everything
        the peer sends afterwards is measured from the new, shorter boundary:
        the counters behind it carry characters the host has already had, under
        numbers the duplicate check is right to call new.

        MEASURED, WS8EOC 2026-09-13 17:14 and 17:48. A 23-byte speed-level-2
        greeting was answered CS1, repeated four times as the five-byte
        speed-level-1 packet `0\r\nW9` -- the acknowledgement never reached the
        gateway -- and the three counters behind it re-sent the remaining
        eighteen bytes. The host read `W9SSJ has 82 daily mSSJ has 82 daily
        minutes remaining`, and the repeat itself was correctly suppressed on
        both arms: the counter law caught the copy and could not see the re-cut.

        DELIVERED CHARACTERS CANNOT BE TAKEN BACK, so what this end is ahead by
        it holds against the fields that follow (`_rx_ahead`, spent in
        `_accept_field`), in this stint and the peer's next. Each cut adds its
        own distance and becomes the field the next copy is measured from, so a
        repeat of it moves nothing. Coded fields are compared as complete
        characters from their saved pre-field decoder state; a wire prefix alone
        says nothing about their character boundary.

        A repeat that EXTENDS the accepted field is the speed-UP re-cut, and
        what it carries past the old boundary is characters the host has never
        had. Suppressed whole they are gone with no line on the log, and the
        layer above is a checksummed protocol: eighteen bytes out of a SID line,
        a `;PQ:` challenge or a compressed body is the session. Only the tail
        goes to the stream, less what the host is already ahead by -- the prefix
        has been delivered once already -- and the counter is spent either way,
        so this changes nothing about what is acknowledged. Returns what the
        host was given.
        """
        if not payload or self._last_rx_field is None:
            return b""
        if (data_type, bytes(payload)) == self._last_rx_field:
            return b""
        last_type, last = self._last_rx_field
        if self._last_rx_decoder is not None and self._last_rx_chars is not None:
            # A coded wire prefix need not end on a character boundary. Compare
            # complete characters decoded from the same pre-field state, and
            # adopt the new boundary's run state only for a proven re-cut.
            decoder = deepcopy(self._last_rx_decoder)
            chars = decoder.feed(payload, data_type)
            previous = self._last_rx_chars
            cut = f"the peer re-cut counter {self.rx_seq} from {len(last)} bytes to {len(payload)}"
            if previous.startswith(chars):
                self._rx_ahead += len(previous) - len(chars)
                fresh = b""
                if len(chars) < len(previous):
                    self.io.log(f"{cut} -> the host is {self._rx_ahead} "
                                f"characters ahead of its stream")
            elif chars.startswith(previous):
                fresh = self._trim_rx_overlap(chars[len(previous):])
                self._hand_up(fresh)
                self.io.log(f"{cut} -> {len(fresh)} characters the host had not had")
            else:
                return b""
            self._rx_decoder = decoder
            self._last_rx_chars = chars
            self._last_rx_field = (data_type, bytes(payload))
            return fresh
        if compress.bit_stream(data_type) or compress.bit_stream(last_type):
            return b""
        if data_type != last_type:
            return b""
        if len(payload) < len(last) and last.startswith(payload):
            self._last_p1_rx_chars = None
            self._rx_ahead += len(last) - len(payload)
            self._last_rx_field = (data_type, bytes(payload))
            self.io.log(f"the peer re-cut counter {self.rx_seq} from "
                        f"{len(last)} bytes to {len(payload)} -> the host is "
                        f"{self._rx_ahead} characters ahead of its stream")
        elif len(payload) > len(last) and payload.startswith(last):
            self._last_p1_rx_chars = None
            tail = payload[len(last):]
            chars = self._rx_decoder.feed(tail, data_type)
            held = min(self._rx_ahead, len(chars))
            self._rx_ahead -= held
            self._hand_up(chars[held:])
            self._last_rx_field = (data_type, bytes(payload))
            self.io.log(f"the peer re-cut counter {self.rx_seq} from "
                        f"{len(last)} bytes to {len(payload)} -> {len(chars) - held} "
                        f"characters the host had not had")
            return chars[held:]
        return b""

    def _answer_cs(self, sl: int, status: int, *, breakin: bool,
                   traffic: bool, new_packet: bool = True,
                   confirmed: bool = False, refused: bool = False,
                   trial: bool = False, behind_cs6: bool = False) -> int:
        """The IRS's one codeword for a packet that decoded, cycle length first.

        CS6 IS THE IRS GRANTING THE ISS'S OWN SUGGESTION. The sending station has
        no gear command of any kind; what it has is status bit 5, and the IRS
        answers a packet whose bit disagrees with the cycle the link is on by
        toggling -- which also acknowledges (`on_rx_cs` has the derivation).
        Measured on the reference: the first bit-5 packet (16.61 s) is answered
        CS6 in its own answer slot (17.41 s), and the ISS's next packet is long.
        The IRS keeps discretion the other way -- DL6MAA's bit-5 drop at 47.87 s
        is answered CS1 and the CS6 comes one packet later -- so granting on the
        first ask is inside the observed envelope, not beyond it.

        NOT A CHANGEOVER PACKET'S BIT, though. The one changeover packet on tape
        with bit 5 up (5.56 s, status 0x20) is followed by SHORT-cycle traffic,
        so whatever that bit is doing there, it is not this request; a changeover
        is answered on the traffic behind it, not geared.

        `cfg.long_cycle` off declines the ask -- the gear codeword goes out
        instead, which is the reference's own way of holding a request -- but it
        never declines the way BACK. A link already long has to be able to come
        home whatever this station's policy for entering one is; only a refusal
        of that ask, below, defers it.

        A REFUSED CS6 IS NOT ASKED AGAIN AT ONCE. The unchanged repeat that
        answers it is acknowledged, and the next `P3_CS6_REFUSED_PACKETS` new
        packets are answered from the gear. Neither the CS6 nor its repeat is
        a reading of the channel, so neither ends the clean run.

        NOR ON THE TRIAL. The first packet at the level our CS4 asked for is
        answered from the gear and the CS6 waits for the packet behind it, as
        DL6MAA's first SL6 field above. A stock ISS takes only an
        acknowledgement as settling its trial: WS8EOC 80 m 2026-11-25 13:18Z
        repeated SL2 seq=1 behind our CS6 (log:408) and SL4 seq=1 behind
        another (log:1762), and 22 of 23 CS6s on a confirmed trial drew the
        same repeat from WS8EOC, K4MSU and K9KDJ, 11-14 to 11-25. It is the
        trial and not the end of the turn: WS8EOC took all 17 long-to-short
        CS6s on the last packet of a turn that was not a trial.

        AND NO CS4 ON THE PACKET BEHIND OUR CS6. Stock PTC-II behaviour answers
        the first packet after its own cycle toggle with a plain acknowledgement
        and asks for the climb no sooner than the packet after that; the clean
        run still counts it. WS8EOC-40 12-18 17:12Z repeated SL3 long seq=3
        unchanged under both our CS4s there. Between two of our own stations
        the trial behind such a CS4 took the word saved from before the CS6,
        which the ISS read as a repeat request, and one counter held for good.
        """
        waiting = new_packet and not breakin and self._cs6_wait > 0
        if waiting:
            self._cs6_wait -= 1
        # Not onto a rung the ladder gives no long frame, either -- SL1 has none
        # (`placement.link_packet` refuses to construct one), and granting it
        # anyway moves OUR raster to the long period while the peer, unable to
        # render the geometry, stays on its short comb. That is how one grant
        # cost 0911 its receive position: 4:4 confirmed before, 6:96 after.
        # The way back to short is still unconditional -- a link already long
        # has to be able to come home regardless of what the ladder holds now.
        asks = (sl != P1_SPEED_LEVEL and not breakin
                # A goodbye is owed its plain acknowledgement, which stock
                # PTC-II behaviour never replaces with a cycle toggle.
                and not status & spec.STATUS_QRT
                # VE3KPG 2026-09-20 repeated the same valid short SL2 field
                # 28 times against our CS6s. Its observed header still owns
                # the cycle: ACK a duplicate on that cycle and clear the
                # unconfirmed request below, rather than negotiating forever.
                # P2 repeats CS6 until the peer changes its cycle.
                and (new_packet or self._ladder is P2_LADDER)
                # The packet our own CS6 brought confirms that command. Its bit
                # 5 says only whether the peer's buffer emptied, and a second
                # CS6 there is the repeat request in the alternation.
                and not confirmed
                and not trial
                and bool(status & spec.STATUS_LONG_CYCLE) != self._cycle_long
                and (self._cycle_long
                     or (self.cfg.long_cycle
                         and self._ladder.long_frame(sl) is not None)))
        if asks and waiting:
            self.io.log(f"P3 CS6 held after the peer's refusal; "
                        f"{self._cs6_wait} more packet(s) without it")
        elif asks:
            if self._ladder is P2_LADDER:
                return CS_CYCLE_TOG
            self._cycle_request = bool(status & spec.STATUS_LONG_CYCLE)
            self._cycle_command_emitted = False
            self.io.log("requesting the peer's cycle-length change -> "
                        f"{'LONG 3.75 s' if self._cycle_request else 'short 1.25 s'}; "
                        "waiting for command emission and peer header")
            return CS_CYCLE_TOG
        if not breakin:
            self._cycle_request = None
            self._cycle_command_emitted = False
        if refused:
            self._cs6_wait = P3_CS6_REFUSED_PACKETS
            self.io.log(f"P3 CS6 refused: the peer repeated seq={status & spec.STATUS_SEQ} "
                        f"on its {'LONG' if self._cycle_long else 'short'} cycle -> ACK; "
                        f"no CS6 for {P3_CS6_REFUSED_PACKETS} packets")
            return CS_ACK
        return self._gear_cs(sl, traffic=traffic, climb=not behind_cs6)

    def _gear_cs(self, sl: int, *, traffic: bool = True, climb: bool = True) -> int:
        """The IRS's one control signal for a packet that decoded: CS1, or CS4.

        THE GEAR IS THE RECEIVING STATION'S TO CHOOSE. M.1798 §4 gives the sending
        station no speed command at all -- CS4 demands the next higher level and
        CS5 demands the next lower one, and both travel from the IRS. So the run of
        clean cycles is counted HERE, at the end that is doing the decoding and so
        is the only one with evidence about the channel. The ISS used to climb on
        its own after `speed_up_after` acknowledgements, which transmits at a level
        the peer never asked for and leaves shrike's own IRS unable to ask at all.

        PACTOR-1 has no ladder. The physical reply depends on baud and ACK
        phase, so ReceiveTurn substitutes CS4 after grant selection.

        WHICH LADDER'S TOP IT STOPS AT is `_top`, and it is the link's own: a
        PACTOR-2 peer asked for SL4 would be asked for a rung this station
        cannot read back (`P2_LADDER`), and PACTOR-3's six do not exist there
        at all.

        P3 counts loaded new CRC-valid traffic. Its opportunity ledger breaks
        the run on channel failures and repairs late CRC attribution; duplicates
        add nothing and preserve that evidence. P2 keeps its existing cadence.
        """
        if sl == P1_SPEED_LEVEL:
            return CS_ACK
        p3 = getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR3
        if not traffic:
            # WHY: P3EFF-1217 K4MSU first-copy CRCs arrived after our ACK.
            # A duplicate adds no clean progress and cannot erase RF evidence.
            if not p3:
                self._clean_run = 0
            return CS_ACK
        if p3 and (self._p3_irs.request is not None or self._p3_climb_from is not None
                   or self._p3_irs.down is not None):
            return CS_ACK
        op = self._receive_opportunity
        restored = (p3 and op is not None and op.current_crc is False
                    and op.crc_phase is not None and any(
                        r.traffic and r.phase is not None and abs(r.phase-op.crc_phase) <= .05
                        for r in self._p3_irs.receptions))
        if not restored:
            self._clean_run += 1
            if p3 and op is not None:
                op.traffic = True
                op.traffic_phase = op.crc_phase
        speed_up_after = self.cfg.p3_speed_up_after if p3 else self.cfg.speed_up_after
        if p3:
            # WHY: P3-GEAR-1217 section 3: no stock re-ask delay is on tape.
            # This bounded exponential delay is conservative LOCAL POLICY.
            speed_up_after *= 2 ** min(3, max(0, self._p3_cs4_failures - 1))
        if (climb and self._clean_run >= speed_up_after and sl < self._climb_top
                and self.cfg.speed_up == "auto"):
            if not p3:
                self._clean_run = 0
            self.io.log(f"clean run -> ask the peer for SL{sl + 1}")
            return CS_SPEED_UP
        return CS_ACK

    def _repeat_gear_cs(self, sl: int, status: int, answer: int, *,
                        breakin: bool = False) -> int:
        """The way out of a run of identical packets answered identically.

        A STALL IS NOT A CHANNEL READING, so `_gear_cs` above cannot see it: that
        count spends accepted traffic, and a peer whose counter never moves
        supplies none. This one spends the answer itself. While the packet
        (level, status byte, counter) and our codeword for it are all unchanged,
        the run grows; anything that differs -- the peer advancing, a gear or
        cycle command going out, a changeover -- starts a new one.

        CS4 IS WHAT SUBSTITUTES. It is a control signal in the acknowledgement's
        own slot, so the repeated counter is still acknowledged and the
        alternation resumes from wherever the peer takes the link next; the run
        restarts, so a peer that goes on repeating is asked again N repeats
        later rather than every cycle. PACTOR-1 can only start a speed-up
        on a new 100 Bd packet, so this repeat policy cannot apply there.

        NOT OVER A GOODBYE. Bit 7 is the peer closing, and its packet is owed
        the acknowledgement `_finish_disconnected` is waiting to key.

        NOT WHILE THE PEER'S TURN IS UNACKNOWLEDGED. A repeated changeover
        packet says our acknowledgement went unread, not that the channel has
        room for a faster level. WS8EOC 0923-1918 repeated its three-byte
        CS3-headed `RMS`, counter 0, and gear 3 keyed CS4 into it six times
        without the counter moving; 2026-09-13 18:49 had stalled the same way
        with no CS4 at all. The run still counts, and the gear is free again
        once the peer advances.

        OUR OWN BREAK-IN IS NOT ON THIS PATH AT ALL: `on_rx_packet` returns at
        `_breakin_armed` a dozen lines above, and the changeover packet goes out
        instead of any codeword.

        AND IT IS STILL A RUNG, so `cfg.speed_up == "hold"` stops it: the exit
        from a stall is the same CS4 the climb keys and the peer answers it the
        same way, by transmitting at a level this end has just been shown it
        cannot read. Under hold the stalled run keeps its ordinary alternation
        word and the stall ends the way it did before this seam existed -- on
        `_silent_cycles` once the peer stops, or on the caller's hold budget.
        """
        # Several physical repeats may decode while the driver gives up a
        # slot. They replace one deferred reply, not several transmitted ACKs.
        # Preview the answer here; only on_cs_emitted commits its history.
        key = (sl, status, answer, self.rx_seq)
        previous = self._repeat_run if key == self._repeat_answer else 0
        # Repeated ACKs cannot supply the clean traffic a failed P3 climb needs.
        backed_off = (getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                      and (self._p3_cs4_failures > 0 or self._p3_irs.request is not None
                           or self._p3_irs.down is not None
                           or self._p3_irs.wire_trial is not None
                           and self._p3_irs.wire_trial.blocks_new_trial))
        if (self.cfg.repeat_gear and previous >= self.cfg.repeat_gear
                and not backed_off
                and self.cfg.speed_up == "auto"
                and answer == CS_ACK and sl != P1_SPEED_LEVEL
                and sl < self._climb_top and not status & spec.STATUS_QRT
                and not (status & spec.STATUS_CHANGEOVER
                         and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3)
                and not breakin):
            answer = CS_SPEED_UP
        self._repeat_pending = key, answer
        return answer

    def _reset_p3_irs(self, *, keep_quality: bool = False) -> None:
        level = self._p3_irs.qualified_level if keep_quality else 1
        self._p3_irs = _P3IrsAdaptation(qualified_level=level)
        self._p3_irs_suspended = None
        self._p3_rx_errors, self._p3_rx_sl = 0, None
        self._p3_climb_from, self._p3_climb_tried = None, False
        self._p3_unread_started, self._p3_unread_down_sent = 0, False
        self._p3_cs4_backoff_sl, self._p3_cs4_failures = None, 0
        self._clean_run = 0

    def _p3_fail_acquisition(self) -> None:
        st = self._p3_irs
        if st.request is not None or self._p3_climb_from is not None:
            self._p3_cs4_backoff_sl = (st.request.origin if st.request is not None
                                      else self._p3_climb_from)
            if st.wire_trial is None or not st.wire_trial.failure_recorded:
                self._p3_cs4_failures += 1
        st.last_failed_request = st.request
        st.request = None
        self._p3_climb_from, self._p3_climb_tried = None, False
        self._clean_run = 0
        st.clean_after = self._receive_opportunity_serial

    def _p3_spend_wire_trial(self, count):
        trial = self._p3_irs.wire_trial
        if trial is None or trial.reply is not None:
            return
        trial.failures += count
        if trial.failures >= 2:
            trial.reply = 1 - trial.saved
            trial.failure_recorded = True
            trial.failed_opportunity = trial.settled
            self._p3_cs4_backoff_sl = trial.origin
            self._p3_cs4_failures += 1

    def p3_trial_response(self):
        """Physical ordinary-climb response, before counter-parity conversion.

        The first failed DATA opportunity repeats CS4; the second rejects
        with the opposite saved word. Fresh information takes the saved word.
        Previewing candidates never spends an opportunity.
        """
        trial = self._p3_irs.wire_trial
        if trial is None or self.role != IRS:
            return None
        if trial.reply is not None:
            return trial.reply if self.rx_seq == trial.counter else None
        op = self._receive_opportunity
        if op is not None and op.token <= trial.opportunity:
            return None
        failed = trial.failures
        if ((op is None and not trial.direct_settled)
                or op is not None and trial.settled != op.token):
            failed += (1 if op is None else
                       1 + max(0, ((op.elapsed_ticks or op.cycle_ticks) - 1)
                                   // op.cycle_ticks))
        return CS_SPEED_UP if failed < 2 else 1 - trial.saved

    def _p3_crc_follows_request(self, request):
        op = self._receive_opportunity
        if request is None or op is None:
            return True
        phase = op.crc_phase
        if phase is not None and request.phase is not None:
            return phase > request.phase + .05
        for record in reversed(self._p3_irs.receptions):
            if phase is not None and record.phase is not None and abs(record.phase-phase) <= .05:
                return (record.token, record.subcycle) > (request.opportunity, 0)
        return op.token > request.opportunity and op.current_crc is not False

    def _p3_observe_reception(self, sl, new_packet, *, breakin=False, late=False, traffic=False, counter=None):
        st = self._p3_irs
        if new_packet and st.ack_run is not None:
            # An advance after CS1/CS2 shows which word the sender took.
            st.ack_run = None if self._p3_memory_cs in (CS_ACK, CS_REQUEST) else 0
        if (st.wire_trial is not None and self._receive_opportunity is None
                and not late and not breakin):
            st.wire_trial.direct_data = True
        req = st.request
        recovered = st.down is not None and not breakin and sl <= st.down.target
        if (not breakin and not late and (new_packet or recovered
                or st.expected_level is None or sl >= st.expected_level)):
            st.expected_level, st.unconfirmed_target = sl, False
        if req is not None:
            target = 3 if req.opening else req.origin + 1
            if sl >= target and self._p3_crc_follows_request(req):
                st.request = None
                st.opening_level = None
                self._p3_climb_from, self._p3_climb_tried = None, False
                self._p3_cs4_failures = 0
                self._p3_cs4_backoff_sl = sl
                self._clean_run = 0
            elif (not late and not breakin and req.opening):
                self._p3_fail_acquisition()
                st.opening_level = None
            elif new_packet and not late and self._p3_climb_tried:
                self._p3_fail_acquisition()
        if (st.request is None and st.opening_level is not None
                and not breakin and not late and (new_packet or sl < st.opening_level)):
            st.opening_level = None
        if st.down is not None and not breakin and (
                st.down.word == CS_NAK or recovered or counter == st.down.counter):
            if st.down.word == CS_NAK:
                # A pending cycle change can make the ISS descend on its
                # own retry count, preserving the counter's parity.
                st.ack_phase = (counter & 1 if sl < st.down.origin
                                and not st.down.cycle_pending else 0)
            st.down = None
            st.opening_level = None
            self._p3_unread_down_sent = False
            if req is not None:
                self._p3_fail_acquisition()
        if (self._p3_cs4_failures and self._p3_cs4_backoff_sl is not None
                and sl > self._p3_cs4_backoff_sl
                and self._p3_crc_follows_request(st.last_failed_request)):
            self._p3_cs4_failures = 0
            self._p3_cs4_backoff_sl = sl
        if late and traffic and self._receive_opportunity is not None and st.request is None:
            phase = self._receive_opportunity.crc_phase
            for record in reversed(st.receptions):
                if phase is not None and record.phase is not None and abs(record.phase-phase) <= .05:
                    record.traffic = True
                    break
            self._p3_restore_clean_run()
        if traffic:
            st.qualified_run += 1
            if st.qualified_run >= 2:
                st.qualified_level = sl
        if self._receive_opportunity is None and req is not None and st.request is req:
            req.remaining -= 1
            if req.remaining <= 0:
                self._p3_fail_acquisition()

    def _p3_note_crc(self, phase, sl, *, data=True):
        op = self._receive_opportunity
        late = False
        if op is not None:
            op.crc, op.crc_phase, op.crc_level = True, phase, sl
            op.crc_peer = True
            peer = getattr(self.io, 'peer', None)
            scope = getattr(peer, '_p3_answer_scope', None)
            current = getattr(peer, '_p3_reply_scope', None)
            if phase is not None and scope is not None and current is not None:
                late = scope(phase, self._cycle_long) != current()
            if op.packet_phase is not None and phase is not None:
                late |= abs(phase - op.packet_phase) > .05
            if phase is not None and (op.packet_phase is not None or scope is not None):
                if not late or op.current_crc is None:
                    op.current_crc = not late
            if not late and data:
                op.current_crc_level = sl
            op.data_crc = data or (op.current_crc is True and op.current_crc_level is not None)
        if not data:
            return late
        if late:
            self._p3_correct_previous_crc(phase, sl)
        else:
            self._p3_rx_errors = 0
            if self._p3_rx_sl is not None and sl != self._p3_rx_sl:
                self._clean_run = 0
                self._p3_irs.qualified_run, self._p3_irs.qualified_level = 0, 1
            self._p3_rx_sl = sl
            if not self._p3_irs.unconfirmed_target:
                self._p3_irs.expected_level = sl
            if op is not None and op.gear_settled:
                self._p3_settle_reception(op)
            elif op is None:
                self._p3_irs.receptions.clear()
                self._p3_irs.failures_before_history = 0
        return late

    def _p3_correct_previous_crc(self, phase, level=None, traffic=False):
        history = self._p3_irs.receptions
        for record in reversed(history):
            if (phase is not None and record.phase is not None
                    and abs(record.phase - phase) <= .05):
                record.crc = True
                record.traffic |= traffic
                if level is not None:
                    record.level = level
                break
        self._p3_recount_failures()
        for record in reversed(history):
            if record.crc and record.level is not None:
                self._p3_rx_sl = record.level
                req = self._p3_irs.request
                if (not self._p3_irs.unconfirmed_target
                        and (req is None or record.token > req.opportunity)):
                    self._p3_irs.expected_level = record.level
                break
        op = self._receive_opportunity
        if (op is not None and op.current_crc is True and op.crc_peer
                and op.current_crc_level is not None):
            # WHY: P3-GEAR section 4 / P3EFF K4MSU late CRCs: a tail
            # reader's older field cannot replace current-cycle DATA evidence.
            self._p3_rx_sl = op.current_crc_level
            if not self._p3_irs.unconfirmed_target:
                self._p3_irs.expected_level = op.current_crc_level
        self._p3_restore_clean_run()

    def _p3_restore_clean_run(self):
        st = self._p3_irs
        if st.request is not None:
            return
        clean = 0
        for record in reversed(st.receptions):
            if (record.token <= st.clean_after or not record.crc
                    or record.level not in (None, self._p3_rx_sl)):
                break
            clean += bool(record.traffic)
        self._clean_run = clean
        if clean >= 2:
            level = next((r.level for r in reversed(st.receptions)
                          if r.crc and r.level is not None), None)
            if level is not None:
                st.qualified_run, st.qualified_level = clean, level

    def _p3_recount_failures(self):
        failures = 0
        for record in reversed(self._p3_irs.receptions):
            if record.crc:
                break
            failures += 1
        else:
            failures += self._p3_irs.failures_before_history
        self._p3_rx_errors = failures

    def _p3_settle_reception(self, op, *, elapsed_ticks=None):
        if (not op.peer_window or self.role != IRS or op.generation != self._link_generation
                or not op.irs_data
                or getattr(self.io, 'protocol', None) != spec.Protocol.PACTOR3):
            return
        ticks = elapsed_ticks or op.elapsed_ticks or op.cycle_ticks
        current = op.current_crc is True or (op.crc and (not op.presence_checked
                              or op.presence_source == 'current CRC'))
        current |= op.qualified and op.presence_source == 'tracked SL1 CRC'
        current &= op.data_crc and op.crc_peer
        history = self._p3_irs.receptions
        if op.crc and op.data_crc and op.crc_peer and not current:
            self._p3_correct_previous_crc(op.crc_phase, op.crc_level)
        record = next((r for r in reversed(history)
                       if r.token == op.token and r.subcycle == 0), None)
        if record is None:
            missed = max(0, (ticks - 1) // op.cycle_ticks)
            if not history and self._p3_rx_errors:
                for n in range(self._p3_rx_errors):
                    history.append(_P3Reception(-op.token, None, False, subcycle=-n-1))
            for n in range(missed, 0, -1):
                phase = (None if op.packet_phase is None else
                         op.packet_phase - n * op.cycle_ticks * self.slot_s)
                history.append(_P3Reception(op.token, phase, False, subcycle=-n))
            # WHY: stock reference facts (12-12) section 5.5; P3-GEAR-1217 section 4,
            # WS8EOC-40 opportunities 168-181: one failure per expected DATA,
            # including skipped/free-running cycles, never per long-frame tick.
            traffic = op.traffic and (op.traffic_phase is None or op.packet_phase is None
                                       or abs(op.traffic_phase-op.packet_phase) <= .05)
            record = _P3Reception(op.token, op.packet_phase, bool(current),
                                  traffic=traffic,
                                  level=(op.current_crc_level or op.crc_level) if current else None)
            history.append(record)
            for old in history[:-128]:
                self._p3_irs.failures_before_history = (
                    0 if old.crc else self._p3_irs.failures_before_history + 1)
            del history[:-128]
            op.gear_settled = True
            trial = self._p3_irs.wire_trial
            if trial is not None and op.token > trial.opportunity:
                trial.settled = op.token
                self._p3_spend_wire_trial(1 + missed)
            req = self._p3_irs.request
            if req is not None and op.token > req.opportunity:
                req.remaining -= 1 + missed
                if req.remaining <= 0:
                    self._p3_fail_acquisition()
        else:
            record.crc = bool(current)
            if current and (op.current_crc_level or op.crc_level) is not None:
                record.level = op.current_crc_level or op.crc_level
        if op.crc and op.data_crc and op.crc_peer and not current:
            self._p3_correct_previous_crc(op.crc_phase, op.crc_level, op.traffic)
        self._p3_recount_failures()
        st = self._p3_irs
        if current:
            self._p3_restore_clean_run()
        else:
            self._clean_run = 0
            st.qualified_run = 0
            st.qualified_level = 1
            if st.opening_level is not None:
                st.opening_failures = max(0, self._p3_rx_errors-st.opening_failure_start)

    def _p3_direct_failures(self, cycles=1):
        """The same ledger for callers advancing without a driver RX token."""
        self._receive_opportunity_serial += 1
        period = LONG_TICKS if self._cycle_long else 1
        op = _ReceiveOpportunity(self._receive_opportunity_serial,
            self._link_generation, peer_window=True, cycle_ticks=period,
            elapsed_ticks=cycles * period)
        self._p3_settle_reception(op)
        trial = self._p3_irs.wire_trial
        if trial is not None:
            trial.direct_settled = True

    def _p3_error_reply(self, sl: int | None = None, *, count: bool = True) -> int:
        """One receive-failure run; candidates preview, finished readers settle."""
        op = self._receive_opportunity
        if sl is not None and self._p3_rx_sl is None:
            self._p3_rx_sl = sl
        req = self._p3_irs.request
        if req is not None and sl is not None and sl > req.origin:
            self._p3_irs.expected_level = sl
        if count:
            if op is not None:
                op.gear_error_counted = True
            else:
                self._p3_direct_failures()
        st = self._p3_irs
        if st.down is not None:
            if (st.down.word == CS_ACK and st.down.target > 1
                    and self._p3_rx_errors >= st.down.failed_at + self.cfg.p3_max_down):
                return CS_NAK
            return st.down.word
        if op is not None and op.late_ack and self.p3_copy_ack is not None:
            return CS_ACK
        failures = self._p3_rx_errors
        if op is not None and op.gear_error_counted and not op.gear_settled and not op.crc:
            failures += 1
        if st.opening_level is not None:
            if failures - st.opening_failure_start >= 2:
                return CS_ACK
            return CS_NAK if st.opening_level == 5 else CS_SPEED_UP
        origin = st.expected_level or self._p3_rx_sl
        if origin is None or origin <= 1:
            return CS_REQUEST
        return CS_NAK if failures >= self.cfg.p3_max_down else CS_REQUEST

    @property
    def p3_maxdown(self) -> bool:
        st = self._p3_irs
        return (st.down is not None and st.down.word == CS_NAK
                or self._p3_rx_errors >= self.cfg.p3_max_down)

    @property
    def _p3_unread_windows(self):
        # Compatibility inspection name; there is only one receive-error count.
        return self._p3_rx_errors

    @property
    def _p3_unread_maxdown(self):
        return self.p3_maxdown

    @property
    def p3_acceptance(self) -> tuple:
        return self.p3_tx_owner[0], self.rx_progress, self.rx_seq, self._rx_seen

    def begin_receive_opportunity(self) -> int:
        """Open one driver RX window whose post-key evidence is not ready yet.

        Optional: ordinary callers retain on_cycle's immediate accounting.
        The driver must finish this token once, after all readers and weak
        observations for the window. P3 receive time without a valid packet
        has a finite budget independent of the driver's hold deadline.
        """
        if self._receive_opportunity is not None:
            raise RuntimeError("the previous receive opportunity is still open")
        self._receive_opportunity_serial += 1
        token = self._receive_opportunity_serial
        self._receive_opportunity = _ReceiveOpportunity(
            token, self._link_generation,
            self.role == IRS or self.unconfirmed_breakin)
        self._receive_opportunity.irs_data = self.role == IRS
        self._receive_opportunity.cycle_ticks = LONG_TICKS if self._cycle_long else 1
        self._burst_at_anchor = False  # No prior window's weak evidence leaks in.
        return token

    def qualify_peer(self, token: int, generation: int, source: str | None) -> bool:
        """One current structural/CRC result; occupancy cannot supply it."""
        op = self._receive_opportunity
        if (op is None or op.token != token or generation != self._link_generation
                or op.generation != generation or op.presence_settled):
            return False
        op.presence_checked = True
        op.qualified = source is not None
        # WHY: CTR-AUDIT-PACTOR-1217 #16 / P3-GEAR section 4: physical
        # attribution cannot manufacture an accepted packet's CRC proof.
        op.presence_source = source or 'unsupported'
        return True

    @property
    def peer_qualified(self) -> bool:
        op = self._receive_opportunity
        return bool(op and op.generation == self._link_generation
                    and (op.qualified if op.presence_checked else op.crc))

    @property
    def peer_frame_qualified(self) -> bool:
        """Qualified on the peer's own frames, which sit on its packet raster;
        an answer word does not."""
        return (self.peer_qualified
                and self._receive_opportunity.presence_source != 'peer control')

    def _note_peer_control(self, cs_index: int) -> None:
        """As ISS, a decoded answer word is the peer there.

        The peer answers an ISS in control words alone, so counting only CRC
        frames called it absent while it asked for our changeover again:
        WS8EOC 11-08 sent seventeen zero-error REQs to a station that had gone
        receive-only. CS3 never counts, because it heads our own changeover
        and can be our transmission heard back.
        """
        op = self._receive_opportunity
        if (self.role == ISS and cs_index in _CS_NAMES and cs_index != CS_BREAKIN
                and op is not None and not op.presence_settled
                and op.generation == self._link_generation):
            op.peer_control = True

    @property
    def p3_peer_receive_owned(self) -> bool:
        """Reader eligibility for the peer's packets.

        The driver still requires its current accepted form, packet raster,
        input coverage and generation. It grants neither an ISS payload turn nor
        credit for an unconfirmed changeover.
        """
        return (self.state in (State.CONNECTED, State.DISCONNECTING)
                and not self.entry_pending
                and (self.role == IRS or self.unconfirmed_breakin))

    @property
    def p3_tx_owner(self) -> tuple:
        return (self._link_generation, self._p3_tx_epoch, self.role,
                self.rx_seq, self.tx_seq)

    def p3_tx_allowed(self, owner=None) -> bool:
        return (self.state in (State.CONNECTED, State.DISCONNECTING)
                and (owner is None or owner == self.p3_tx_owner))

    def _cancel_p3_proposals(self) -> None:
        self._p3_tx_epoch += 1
        self._p3_changeover_id = None
        self._repeat_pending = None
        self._turn_ack_pending = self._turn_ack_owed = False
        self._turn_ack_cycle = self._turn_head_wait = False
        self._breakin_armed = self._breakin_invited = False
        cancel = getattr(self.io, 'cancel_peer_transmissions', None)
        if cancel is not None:
            cancel()

    def settle_peer_presence(self, *, elapsed_ticks=None) -> bool:
        """Settle current evidence and elapsed lifetime once, before any key.

        No verdict stops a key: every slot is answered whatever the peer's
        support, and the CRC-free lifetime ends a peer that has really gone,
        with a goodbye.
        """
        op = self._receive_opportunity
        if op is not None and op.generation != self._link_generation:
            op.presence_settled = True
            return self.state in (State.CONNECTED, State.DISCONNECTING)
        if (op is None or op.presence_settled
                or getattr(self.io, 'protocol', None) != spec.Protocol.PACTOR3
                or self.state not in (State.CONNECTED, State.DISCONNECTING)
                or not op.peer_window):
            return self.state in (State.CONNECTED, State.DISCONNECTING)
        ticks = (elapsed_ticks if elapsed_ticks is not None else
                 op.elapsed_ticks or (LONG_TICKS if self._cycle_long else 1))
        if type(ticks) is not int or ticks < 1:
            raise ValueError('elapsed_ticks must be a positive integer')
        op.presence_settled = True
        if op.peer_control and not self.peer_qualified:
            op.presence_checked = op.qualified = True
            op.presence_source = 'peer control'
        qualified = self.peer_qualified
        current_crc = (op.current_crc is True or (op.crc and (not op.presence_checked
                                  or op.presence_source == 'current CRC')))
        current_crc = current_crc or (qualified and op.presence_source == 'tracked SL1 CRC')
        # An IRS answers our turn in control words and never in a CRC frame.
        current_crc = current_crc and op.crc_peer or op.peer_control
        self._p3_settle_reception(op, elapsed_ticks=ticks)
        if qualified:
            self._resumed_unread = False
            self._handback_changeover = None
        if current_crc:
            self._silent_cycles = 0
        elif op.crc and op.silence_before_crc is not None:
            # Backstop delivery precedes physical attribution. It cannot
            # forgive absence in the current receive opportunity.
            self._silent_cycles = max(self._silent_cycles, op.silence_before_crc)
        # A decoded previous copy retains the existing peer-liveness credit;
        # the DATA failure ledger above still charges the current unread cycle.
        live_crc = current_crc or (op.crc and op.crc_peer and qualified
                                    and op.presence_source == 'previous CRC')
        self._p3_crc_wait_ticks = (0 if live_crc else self._p3_crc_wait_ticks + ticks)
        self._dark_windows = 0 if qualified else self._dark_windows + 1
        self.io.log(f'P3 presence opportunity={op.token} generation={op.generation} '
                    f'qualified={qualified} source={op.presence_source} '
                    f'unsupported={self._dark_windows} '
                    f'crc_ticks={self._p3_crc_wait_ticks}/{P3_CRC_WAIT_TICKS}')
        if self.state not in (State.CONNECTED, State.DISCONNECTING):
            return False
        if self._p3_crc_wait_ticks >= P3_CRC_WAIT_TICKS and not self._qrt_pending:
            if self.transfer_unconfirmed is None:
                self.retain_unconfirmed('no current CRC within receive lifetime')
            self._give_up('no CRC-valid PACTOR-3 packet within the receive budget')
        return True

    def cancel_receive_opportunity(self, token: int) -> None:
        """Retire an interrupted driver window without accounting incomplete RX.

        A completed window needs no cleanup. A different live token still
        belongs to its owner and must never be cancelled by stale teardown.
        This emits nothing and neither resets the link nor forgives errors.
        """
        if type(token) is not int or token <= 0:
            raise ValueError("invalid receive opportunity token")
        opportunity = self._receive_opportunity
        if opportunity is None:
            return
        if token != opportunity.token:
            raise ValueError("the receive opportunity token does not match")
        self._receive_opportunity = None
        self._burst_at_anchor = False

    def finish_receive_opportunity(self, token: int) -> None:
        """Settle one IRS silence decision without emitting another response."""
        opportunity = self._receive_opportunity
        if opportunity is None:
            raise RuntimeError("no receive opportunity is open")
        if type(token) is not int or token != opportunity.token:
            raise ValueError("the receive opportunity token does not match")
        if opportunity.generation != self._link_generation:
            self._receive_opportunity = None
            return
        if not self.settle_peer_presence():
            self._receive_opportunity = None
            return
        self._p3_settle_reception(opportunity)
        self._receive_opportunity = None
        self._burst_at_anchor = False
        if (self.role != IRS or self.state not in (State.CONNECTED, State.DISCONNECTING)
                or self._qrt_pending or self._rx_close_pending):
            return
        p3 = getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR3
        current = (opportunity.current_crc is True or (opportunity.crc
                   and (not p3 or not opportunity.presence_checked
                        or opportunity.presence_source == 'current CRC')))
        current |= p3 and opportunity.presence_source == 'tracked SL1 CRC'
        current &= opportunity.crc_peer
        if current:
            self._silent_cycles = 0
            if p3:
                self._p3_crc_wait_ticks = 0
        elif opportunity.silence_pending or p3 and opportunity.irs_data:
            # WHY: CTR-AUDIT-PACTOR-1217 #16 / stock reference facts (12-12) section 7:
            # matched structure is timing evidence, not a completed decode.
            if (not p3 and (opportunity.occupied or opportunity.carrier)
                    and not self._recovering):
                self.io.log('a burst where the answer is due -> not counting this cycle')
            else:
                self._silent_cycles = max(self._silent_cycles,
                                          opportunity.silence_before_crc or 0)
                self._charge_irs_silence(host_error_counted=opportunity.host_error_counted,
                                         checked=opportunity.presence_checked,
                                         lifetime_owned=p3 and opportunity.peer_window)

    def _charge_irs_silence(self, *, host_error_counted: bool = False,
                            checked: bool = False, lifetime_owned: bool = False) -> None:
        """Queue the current miss, or charge it immediately for legacy callers."""
        if getattr(self.io, "awaiting_granted_entry", lambda: False)():
            # The called station's own grant went out in this slot: the caller
            # is keying the entry packet it was told to, in a waveform this
            # PACTOR-1 receiver reads only behind its key. `GRANT_BUDGET` bounds
            # the run, then the ordinary codeword and this budget resume.
            self.io.log("nothing read behind our grant -> the caller's entry "
                        "is due; not counting this cycle")
            return
        if self._receive_opportunity is not None:
            self._receive_opportunity.silence_pending = True
            return
        self._silent_cycles += 1
        if checked and self._handback_changeover is not None:
            self._handback_quiet += 1
            if self.cfg.p3_handback_silence == "qrt":
                self._resumed_unread = True
        exhausted = (not host_error_counted and self._charge_host_air_error()
                     if self.cfg.host_error_limit is not None
                     else self._silent_cycles > self.cfg.max_retries)
        # While the CRC-free lifetime runs it ends a PACTOR-3 link; a caller
        # that opens no receive opportunity has none, and this budget does.
        p3 = getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
        # WS8EOC 2026-11-14 05:42Z went silent after 34 REQs to our
        # changeover; the lifetime let 37 ACKs go out into nothing before the
        # operator ended it.
        # WHY: P3-GEAR-1217 section 4 / CTR audit #16: current DATA
        # failures and decoded-peer liveness have different clocks. A previous
        # CRC can leave the driver lifetime at zero without closing that owner.
        lifetime = ((self._p3_crc_wait_ticks or lifetime_owned)
                    and self.cfg.host_error_limit is None and not (
                        self._resumed_unread and self.cfg.p3_resumed_silence != 'lifetime'))
        if exhausted and not (p3 and lifetime):
            if p3 and self.transfer_unconfirmed is None:
                self.retain_unconfirmed("no decodable traffic from the peer")
            self._give_up("no decodable traffic from the peer")

    def note_peer_heard(self) -> None:
        """Somebody is transmitting on this frequency, contents unknown.

        Deliberately the weakest thing in the module: it carries no callsign, no
        codeword and no sequence, so it can never bring a link up or advance one.
        What it does carry is that the channel is not empty, and two decisions
        turn on nothing stronger -- the connect budget, which shrike was measured
        spending while WS8EOC was still calling it, and the yield-and-listen
        recovery in `_on_nak`, whose premise is a station we can hear and cannot
        read. Both are questions about the air rather than about the far end.

        SO "CONTENTS UNKNOWN" IS A CONDITION ON THE CALLER, not a description of
        this line. Weak evidence is admitted here because the unreadable station
        might be the one we are trying to raise; a frame that decoded and was
        then refused has answered that question the other way, and passing it
        here spends the budget of a call on the occupant we should be yielding
        to. `ptc.PtcHost.on_rx_event` refuses three frames on exactly that
        ground -- one in PACTOR-2 or PACTOR-3, a bare CS2, a bare CS3 -- and
        forwards none of them. The refusal below is not one: a connect burst
        that reaches it NAMES THIS STATION, so the caller may well be the
        station we are calling, and only the direction is wrong.
        """
        self._peer_heard = True
        self._entry_activity = True

    def note_peer_answering(self) -> None:
        """A codeword from the peer IN THE ANSWER SLOT: it is the receiving end.

        The refutation of `_peer_asked_for_channel`, and it is stronger evidence
        than the thing it refutes. An IRS owes the ISS one control signal a
        cycle and sends nothing else; a station transmitting one is holding the
        receiving role, whatever this end's retry counter has reached.

        WS8EOC, 2026-08-26. The gateway sent `0x59A` at zero bit errors on
        thirty-six consecutive cycles -- ten of them read here -- and the link
        reversed anyway, because the only thing the yield asked was whether
        somebody was keying. Both ends then held the receiving role, and the
        rotation into a role the peer had not agreed to put this station's
        codeword 69 ms in front of the gateway's answer instant for five cycles.
        An unassigned word counts: `pactor1.CS_59A` is not an acknowledgement
        and drives nothing else here, but a twelve-bit word read at zero of
        twelve in the slot the IRS owes us is that station answering.
        """
        self._peer_asked_for_channel = False
        # REQ revokes an empty standing request's hand-back suppression, but
        # cannot revoke a data-bearing grant or acknowledge our opening bytes.
        if not (self.unconfirmed_breakin
                and self._p3_data_turn_grant
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3):
            self._peer_wants_us_sending = False
            self._p3_data_turn_grant = False
            self._p3_empty_turn_grant = None

    def note_entry_window_truncated(self, truncated: bool = True) -> None:
        if (self.entry_pending or self.p2_entry_pending) and self.upgrade_unanswered:
            self._entry_window_truncated = truncated
            if truncated:
                self._entry_p1_current = False

    def note_entry_window_observed(self) -> None:
        """The reader captured this cycle's whole P1 reply interval.

        Quiet is only ever counted from this report. A window that is skipped,
        cut at either end or never handed to the reader says nothing here, and
        so can never read as silence.
        """
        self._entry_window_observed = True

    def note_entry_p1_word(self) -> None:
        """The peer answered this entry with a PACTOR-1 control word, not a grant."""
        self._entry_p1_word = True

    def note_entry_grant_repeat(self, reply_token=None) -> None:
        if not self.entry_pending or self._unanswered_upgrade is None:
            return
        if reply_token not in self._entry_reply_credits:
            self._entry_partial_owned |= self._upgrade_reply_owed
        self.note_upgrade_unread(p1=False, reply_token=reply_token)
        self.note_entry_window_truncated(True)

    def note_upgrade_unread(self, *, p1: bool = False, reply_token=None) -> None:
        """A repeated grant requests entry again; it acknowledges no entry bytes.

        Count an emitted entry's owned reply once, even if partial and complete
        readers report the same window. Granted P3 keeps these counts for
        reverse-channel diagnostics: `_service_granted_entry` keeps keying
        the entry for as long as the peer asks.

        Outside granted P3 entry, retain the existing bounded credit for an
        unassigned word. KB5LZK's P1 session on 2026-09-16 carried ten grants in
        sixteen slots; those are answered cycles, not silent packet losses.
        Ordinary assigned repeat requests still have their own retry policy.
        """
        if reply_token is not None:
            if reply_token in self._entry_reply_credits:
                if p1:
                    self._entry_p1_current = self._entry_reply_credits[reply_token]
                return
            self._entry_reply_credits[reply_token] = self._upgrade_reply_owed
        if self._unanswered_upgrade is not None:
            self._entry_p1_current = p1 and self._upgrade_reply_owed
            self._upgrade_asked = True
            self._upgrade_owned_grant |= self._upgrade_reply_owed
            self._upgrade_reply_owed = False
        self._granted_cycle = True
        if self._inflight is not None and self._grant_run < ENTRY_GRANT_CYCLES:
            self._inflight.retries = 0

    def note_burst(self, gap_ms: float, *, at_anchor: bool = False) -> None:
        """A burst this cycle carried, at the turnaround it implies.

        Presence with a POSITION on it, and the position is the whole point. This
        layer cannot see the channel, so when the upgrade window ran out it said
        "nothing decoded" -- which on 2026-08-26 stood over four arms whose cycles
        each carried a zero-error codeword 150 ms further out than the window was
        looking. The line said the peer had gone quiet; the peer had not moved.

        The turnarounds are kept rather than counted, because where they were is
        what tells a reader whether the window was in the wrong place or the far
        end was genuinely somewhere else.

        `at_anchor` IS WHAT THE LINK-DEAD BUDGET SPENDS ITSELF AGAINST, and it is
        the caller's band test -- the bounds `onair._MasterGrid._acquire` accepts
        a turnaround inside, which is where an answer to our own transmission has
        to fall and nowhere else in the cycle. It is a claim about a slot and not
        about a station, and that is enough: the answer instant is a property of
        THIS link, corroborated at the connect and re-measured off every decode
        since, so a station outside the link has no reason to key on it.

        `note_peer_heard` is the same evidence with the position thrown away, and
        the difference is measured. KB5LZK, 2026-08-28: ten cycles of a dead link
        forgiven on presence alone -- two of them with the grid reporting nothing
        heard at all, and the rest putting the burst at -17, -79, -92, -107, -156
        or -216 ms, where an answer has to fall between 40 and 130. Not one was
        in the band, and a negative gap is a burst that began under our own
        carrier, which `_upgrade_window_ended` says nothing about the far end is
        knowable across.
        """
        if self._receive_opportunity is not None:
            self._receive_opportunity.occupied |= at_anchor
            self._burst_at_anchor = self._receive_opportunity.occupied
        else:
            self._burst_at_anchor = at_anchor
        self._entry_activity = True
        if self._unanswered_upgrade is not None:
            self._upgrade_bursts.append(gap_ms)
            if self.entry_pending:
                del self._upgrade_bursts[:-64]

    def note_peer_carrier(self) -> None:
        """This receive window carried a PACTOR-3 carrier, read or not."""
        self._entry_activity = True
        if self._receive_opportunity is not None:
            self._receive_opportunity.carrier = True

    @property
    def awaiting_close_answer(self) -> bool:
        """A keyed P3 data field holds up the goodbye and no ID has been allowed yet."""
        return (self._disconnect_ticks is not None and self._disconnect_id_ticks is None
                and self._p3_data_inflight and self._inflight.sent_sl is not None
                and bool(self._inflight.payload))

    def note_answer_energy(self) -> None:
        if self.awaiting_close_answer:
            self._disconnect_id_ticks = GOODBYE_ID_TICKS

    def note_unreadable_answer(self, *, answer: bool = False) -> None:
        """The slot an answer is due in was OCCUPIED, by nothing this station reads.

        `note_burst` with the turnaround taken away, because there is no
        turnaround to give: the evidence behind this is a channel standing over
        its own floor across the whole band an answer to our transmission has to
        land in, and nothing here found an edge to time. Both ways of losing one
        are on file -- WS8EOC's bursts on 2026-08-28 are already up when the T/R
        mute lifts, and KB5LZK's on 2026-08-29 arrive at an ordinary 61-76 ms and
        are rejected by a detector shaped like PACTOR-1. Fifteen consecutive
        listen windows apiece, every one logged as `nothing heard`, and the retry
        budget spent against a station transmitting in all of them.

        THE CYCLE IS SPENT OR IT IS NOT, and that is the whole of what this
        decides. It reaches `_burst_at_anchor`, which is the finding `on_cycle`
        forgives an IRS cycle on, and `_peer_heard`, which holds the connect
        budget open -- both questions about whether anyone is transmitting,
        neither of them an identification. It advances no counter, acknowledges
        nothing and authorises no changeover, because a burst nobody read is not
        a codeword.

        AND IT DOES NOT END A LINK. It did, for one release: an ISS holding the
        channel to repeat a packet the far end had stopped acknowledging signed
        off on this alone. What that reached on 2026-09-04 was band noise -- the
        two loudest windows of a distribution spanning 8.6 dB, neither carrying
        anything any decoder on this station or SCS's own could name -- and a
        gateway that had granted PACTOR-3 four times was left calling into a
        link we had torn down. The strand ends where it always did, on the retry
        budget, and this holds a cycle.
        """
        self.note_answer_energy()
        self._burst_at_anchor = True
        self._entry_activity = True
        if self._receive_opportunity is not None:
            self._receive_opportunity.occupied = True
        self._peer_heard = True
        # Only a burst that began at the turnaround is an answer. One already
        # standing there, or one the role gives to the peer's own packet, is the
        # peer still keying as the ISS.
        if answer and self.unconfirmed_breakin:
            self._inflight.heard = True
        if (answer and self._inflight is not None
                and self._inflight.sent_sl is not None
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3):
            # An unread answer may have been the ACK; a later CS5 cannot prove
            # that the peer never delivered the earlier copy.
            self._inflight.delivery_uncertain = True
            self._inflight.cs5_recut = False
        if self._unanswered_upgrade is not None:
            self._unreadable_answers += 1

    def _upgrade_window_ended(self) -> str:
        """Which state the RECEIVER was in when the upgrade window ran out.

        Three of them, and until the turnaround was reported signed they were
        one sentence -- `the peer never took the entry packet` -- printed over
        all three. They call for opposite things: a dead band, a receive path to
        fix, and a transmitter to get off the peer's raster.

        A NEGATIVE TURNAROUND IS OUR OWN CARRIER. `note_burst` is fed
        `_MasterGrid.nearest_air_gap_n`, samples from OUR waveform ending to the burst,
        and a negative one is a burst that began while we were still keyed.
        Nothing about the far end is knowable on such a cycle: the head of its
        codeword is under our emission and is not in any recording of ours.
        WS8EOC 2026-08-26 spent the whole of one window there -- the log read
        `nearest at 1212 ms` for eleven cycles, which is the same -38 ms
        measured around the cycle instead of about it.

        The peer's own answers are not in this branch at all: a cycle that
        carried a codeword spends `_upgrade_requests`, above.
        """
        grants = "grant" if self._upgrade_requests == 1 else "grants"
        prefix = (f"After {self._upgrade_requests} repeated {grants}, "
                  f"{self._unanswered_upgrade} consecutive unanswered attempts: "
                  if self._upgrade_requests else "")
        if not self._upgrade_bursts:
            if self._unreadable_answers:
                # AND IT IS NOT SILENCE. A slot standing over its own floor with
                # no onset in it is a peer transmitting something this station
                # has no reader for, and "nothing at all" would misreport it.
                return (prefix + f"THE ANSWER SLOT WAS OCCUPIED on "
                        f"{self._unreadable_answers} of the "
                        f"{self._unanswered_upgrade} cycles in the current silent run and "
                        f"nothing in it was PACTOR-1 -- no codeword, no burst at "
                        f"the tones, and a channel over its own floor exactly "
                        f"where our answer is due")
            return (prefix + f"WE HEARD NOTHING AT ALL in {self._unanswered_upgrade} "
                    f"cycles in the current silent run -- no codeword, and no burst at "
                    f"the peer's tones either")
        lo, hi = min(self._upgrade_bursts), max(self._upgrade_bursts)
        where = f"{lo:.0f}" if round(lo) == round(hi) else f"{lo:.0f} to {hi:.0f}"
        under = [g for g in self._upgrade_bursts if g < 0]
        if under:
            return (prefix + f"WE WERE TRANSMITTING OVER THE ANSWER on {len(under)} of "
                    f"the {len(self._upgrade_bursts)} cycles that carried a "
                    f"burst -- it began up to {-min(under):.0f} ms before our "
                    f"own audio ended, so its head is under our carrier and no "
                    f"receiver recovers that. Turnarounds {where} ms")
        return (prefix + f"WE READ NO CODEWORD in {self._unanswered_upgrade} cycles since "
                f"the upgrade, though the window carried "
                f"{len(self._upgrade_bursts)} burst(s) at a turnaround of "
                f"{where} ms that no reader took")

    # ==================================================================== #
    # Cycle tick — the ISS drives one packet per grid cycle
    # ==================================================================== #
    @_owner_operation
    def on_cycle(self, *, elapsed_ticks: int = 1, cycle_ticks: int = 1,
                 response_emitted: bool | None = None) -> None:
        """Age elapsed base slots, then service at most one present opportunity.

        ``elapsed_ticks`` charges teardown time, including skipped slots.
        ``cycle_ticks`` advances only the present opportunity's cycle gate:
        a driver already stepping complete long cycles passes LONG_TICKS.
        Historical slots never replay packet emissions or replace a queued ACK.
        Both counts must be positive integers. Time preceding a newly requested
        disconnect must be accounted before that decision, not charged to it.
        """
        for name, ticks in (("elapsed_ticks", elapsed_ticks),
                            ("cycle_ticks", cycle_ticks)):
            if not isinstance(ticks, int) or isinstance(ticks, bool) or ticks < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR1
                and self.state == State.CONNECTED):
            # Standing rule "never fix a stall by disconnecting";
            # stock reference facts (12-12) §7: MAXErr is 70 undecoded cycles.
            self._p1_silent_cycles = (0 if self._p1_decoded_cycle
                                      else self._p1_silent_cycles + elapsed_ticks)
            self._p1_decoded_cycle = False
        if self._entry_close_limit:
            # Charge skipped and refused slots too. The first slot after the
            # last answer window belongs to the original one-shot P1 QRT.
            if not self.answering_grant:
                self._entry_close_limit = 0
            elif self._disconnect_ticks + elapsed_ticks > self._entry_close_limit:
                self.io.prepare_p1_entry_goodbye(local=True)
                self._entry_close_limit = 0
        if self._entry_local_close:
            if self._inflight is None:
                # One current grid opportunity, never retained data or a repeat.
                self._start_next_packet()
            else:
                self.goodbye_unplaceable = not self.said_goodbye
                result = "QRT sent but unconfirmed" if self.said_goodbye else "QRT unplaceable"
                self.io.log(f"{result}; closed locally after one slot, peer shutdown unconfirmed")
                self._finish_disconnected()
            return
        # No old grant survives a quiet, unavailable or skipped answer window.
        if not self._upgrade_asked or elapsed_ticks > 1 or self._entry_window_truncated:
            self._entry_p1_current = False
        if self._receive_opportunity is not None:
            if not self._receive_opportunity.presence_settled:
                self._receive_opportunity.elapsed_ticks += elapsed_ticks
        sending, self._peer_packet_cycle = self._peer_packet_cycle, False
        held, self._rx_held = self._rx_held, False
        if self._mail_cs4_wait is not None:
            self._mail_cs4_wait += elapsed_ticks
            if self._mail_cs4_wait >= self.cfg.p3_mail_cs4_wait_ticks:
                self._end_mail_unconfirmed()
                return
            answered, self._rx_this_cycle = self._rx_this_cycle, False
            if not answered or self._refused_burst:
                self._mail_cs4_resend()
            return
        self._grant_run = self._grant_run + 1 if self._granted_cycle else 0
        self._granted_cycle = False
        if self.robust_setup:
            # The bridge owns these slots and ticks none of them, so a setup
            # that is being ticked has no bridge to finish it.
            self._connect_retries += 1
            limit = self.cfg.host_error_limit
            if self._connect_retries > (limit if limit not in (None, 255)
                                        else self.cfg.max_connect_retries):
                self.io.log("robust link setup never took our callsign -> abort")
                self.on_host_abort()
            return
        if self.state == State.CONNECTING and self.role == ISS:
            # A cycle in which the peer was heard does not count against the
            # budget. Observed on the air: WS8EOC kept calling once a second long
            # after shrike had given up and dropped the link -- the operator could
            # hear it answering a transmitter that had stopped listening. Its
            # bursts are often too poor at this SNR to raise `p1reply`, so the
            # retry counter ran out while the far end was plainly still there.
            #
            # Presence is not an answer and does not connect anything; it only
            # buys another cycle. The total is still bounded by the caller's
            # --max-cycles, so this cannot call forever at a dead frequency.
            if self._peer_heard:
                self._peer_heard = False
                # SOMEBODY, not the peer: `note_peer_heard` says so in its own
                # first line, and what sets it is undecoded energy carrying no
                # callsign, codeword or sequence. Calling that "the peer" in a
                # line the operator reads asserts an identification nothing here
                # made -- and this one drives behaviour, since it spends a retry.
                self.io.log("somebody still transmitting -> not counting this retry")
            else:
                self._connect_retries += 1
                if self.connect_fallback_after is not None \
                        and self.connect_variant == "robust" \
                        and self._connect_retries >= self.connect_fallback_after:
                    self.connect_variant = "normal"
                    self.io.log(f"ROBUST CALL UNANSWERED AFTER "
                                f"{self.connect_fallback_after} "
                                "-- FALLING BACK TO A NORMAL CONNECT")
            exhausted = (self.cfg.host_error_limit != 255
                         and self._host_sync_packets >= self.cfg.host_error_limit
                         if self.cfg.host_error_limit is not None
                         else self._connect_retries > self.cfg.max_connect_retries)
            if exhausted:
                self.io.log("connect retries exhausted -> abort")
                self.on_host_abort()
                return
            self._host_sync_packets += 1
            self.io.connect_burst(self.mycall, self.dxcall)  # resend connect
            return
        if self.state not in (State.CONNECTED, State.DISCONNECTING):
            return
        if self._terminal_confirm_pending:
            self._terminal_confirm_ticks += elapsed_ticks
            if self._terminal_confirm_ticks > GOODBYE_CYCLES:
                self.io.log("P3 marker unconfirmed -> closed locally, peer shutdown unconfirmed")
                self._finish_disconnected()
                return
            # The final marker always has a short SL1 geometry. Emit at most
            # one current opportunity; elapsed historical slots only age it.
            rendered = self.io.send_p3_terminal(self._terminal_header)
            if rendered != REFUSED:
                self._terminal_confirm_emitted = True
            return
        if self._disconnect_ticks is not None and not self.said_goodbye:
            placement_ticks = elapsed_ticks
            if self._disconnect_id_ticks:
                held_ticks = min(elapsed_ticks, self._disconnect_id_ticks)
                self._disconnect_id_ticks -= held_ticks
                placement_ticks -= held_ticks
            self._disconnect_ticks += placement_ticks
            if self._disconnect_ticks >= GOODBYE_PLACE_TICKS:
                self.goodbye_unplaceable = True
                self.io.log("goodbye could not be placed -> link down")
                self.io.log("QRT unplaceable; closed locally, peer shutdown unconfirmed")
                self._finish_disconnected()
                return
        period = LONG_TICKS if self._cycle_long else 1
        if sending and self._closing_across_changeover():
            # A fresh CS3 every cycle must still spend the answer budget.
            sending = False
        # Teardown clocks must advance even when no current transmission is
        # eligible. Their residual base ticks are independent of RX phase:
        # a fresh frame cannot keep restarting an unanswered-goodbye timeout.
        if self._rx_close_pending:
            cycles, self._rx_close_subtick = divmod(
                self._rx_close_subtick + elapsed_ticks, period)
            self._rx_close_cycles += cycles
            if self._rx_close_cycles > GOODBYE_CYCLES:
                self.io.log("the received goodbye ACK could not be emitted -> link down")
                self._finish_disconnected()
            return
        tearing_down = self.said_goodbye or (
            self.goodbye_breaks_in and self._qrt_pending
            and self._disconnect_ticks is None)
        if self._qrt_turn_head:
            self._qrt_turn_head = False
            # Only the tick knows that no body followed the second head.
            if not self._rx_this_cycle and not self._rx_seen:
                self._qrt_reclaim = True
                self._qrt_turn_wait = 0
        if tearing_down and (not sending or getattr(self.io, "protocol", None)
                             in (spec.Protocol.PACTOR1, spec.Protocol.PACTOR2)):
            # A repeated CS3, idle or grant can occupy every answer slot.
            # Charge elapsed cycles even when no retry can be sent.
            cycles, self._goodbye_subtick = divmod(
                self._goodbye_subtick + elapsed_ticks,
                1 if self._qrt_keyed is not None else period)
            self._goodbye_cycles += cycles
            cap = GOODBYE_CYCLES
            if self.goodbye_breaks_in and not self._qrt_reclaim:
                cap += BREAKIN_GOODBYE_CYCLES
            if self._goodbye_cycles > cap:
                self.io.log(f"the goodbye went unanswered for {cap} cycles -> link down")
                self.io.log("QRT sent but unconfirmed; closed locally, peer shutdown unconfirmed"
                            if self.said_goodbye else
                            "QRT never keyed: the break-in that takes the link for it went "
                            "unanswered; closed locally, the peer is left receiving")
                self._finish_disconnected()
                return
        if self._cycle_long:
            # A caller on the short raster advances one tick; a caller already
            # at the next long opportunity advances LONG_TICKS. Collapse any
            # crossed boundaries into this one action, retaining phase.
            cycles, self._subtick = divmod(self._subtick + cycle_ticks, LONG_TICKS)
            if not cycles:
                return
        if self._turn_head_wait:
            # The peer's CS3 head says our changeover went unread. Key it again
            # on this slot; the peer is there, so no retry is spent.
            self._turn_head_wait = self._rx_this_cycle = False
            packet = self._inflight
            if packet is not None and packet.breakin:
                self._sent(self.io.send_packet(packet.sl, packet.payload, packet.status,
                                               breakin=True))
                return
        if self.role == IRS:
            if self._empty_turn_pending and not self._empty_turn_ready():
                self._empty_turn_pending = False
                if self._breakin_invited and not self._qrt_pending:
                    self._breakin_pending = self._breakin_armed = self._breakin_invited = False
                    self.io.send_cs(CS_ACK if self._rx_this_cycle else CS_REQUEST)
            if self._turn_ack_cycle:
                self._turn_ack_cycle = self._rx_this_cycle = False
                self._breakin_armed = False
                self._silent_cycles = 0
                return  # Includes synchronous ACK emission before this tick.
            armed, self._breakin_armed = self._breakin_armed, False
            if (self._handback_changeover is not None and not self._qrt_pending
                    and self.cfg.p3_handback_silence == "resume"
                    and self._handback_changeover.heard
                    and self._handback_quiet >= self.cfg.p3_breakin_tries):
                self._resume_own_turn()
                return
            reject_pending = getattr(self.io, "p1_reject_pending", False) is True
            qrt_waiting = self._qrt_pending and (reject_pending or not self._qrt_placement_ready())
            if self._qrt_turn_wait:
                self._qrt_turn_wait = max(0, self._qrt_turn_wait - elapsed_ticks)
            if (not self._turn_ack_owed and not reject_pending and not qrt_waiting
                    and ((self._breakin_pending and (armed or self._qrt_pending and not held))
                         or self._reclaiming)):
                # The link is taken by SENDING THE FIRST PACKET OF IT, whose head
                # is CS3. Nothing else goes out this cycle, and nothing waits for
                # the next one: the packet occupies the control-signal slot, which
                # is what the 840 ms grid rotation is for.
                #
                # ONLY BEHIND A PACKET THAT DECODED, because the CS3 IS that
                # packet's acknowledgement: the peer settles its inflight on
                # hearing one (`_yield_link(acked=True)`), which is only true if
                # we read it. `armed` is set where the ack was withheld for
                # exactly this burst, and consumed here whether or not it fires.
                #
                # The QRT goodbye is exempt, because it must not depend on the
                # peer still being readable: a hold budget expires against a
                # faded or silent station too, and the alternative to a blind
                # CS3 there is vanishing without the sign-off. The settle it
                # forces at the peer costs nothing the teardown does not
                # already cost -- an inflight the link ends under is lost with
                # or without the courtesy. Not behind a CRC-valid packet this
                # end held back, though: settled at the peer and never
                # delivered here, that one is lost by the courtesy itself.
                #
                # AND SO IS THE RECLAIM, on a stronger version of the same
                # argument: the finding that authorises it (`RECLAIM_CODEWORDS`)
                # is that the peer is sending no packets at all, so there is no
                # inflight at the far end for the blind CS3 to settle wrongly.
                # Waiting for a packet to ride behind would be waiting for the
                # very thing whose absence is the fault.
                #
                if getattr(self.io, "breakin_rides_a_packet", True):
                    # A refused changeover never tells the peer to yield. Keep
                    # receiving on the old grid until a packet actually keys;
                    # otherwise the driver rotates its receive window by 840 ms
                    # while the peer continues sending on the original raster.
                    seq, inflight = self._next_seq, self._inflight
                    state, goodbye = self.state, self.said_goodbye
                    level, empty_turn = self._sl, self._empty_turn_active
                    if self._empty_turn_pending:
                        self._sl = self.cfg.min_sl
                        self._empty_turn_active = 'opening'
                    self._next_seq = 0
                    rendered = self._start_next_packet(breakin=True)
                    return self._changeover_sent(
                        rendered, seq, inflight, state, goodbye, level, empty_turn, armed)
                else:
                    self._take_link()
                    self._next_seq = 0
                    self.io.send_cs(CS_BREAKIN)
                return
            if self._rx_this_cycle:
                self._rx_this_cycle = False      # on_rx_packet already answered it
                if (getattr(self.io, 'protocol', None) != spec.Protocol.PACTOR3
                        or self._receive_opportunity is None):
                    self._silent_cycles = 0
                return
            if qrt_waiting:
                return self._changeover_reply_sent(self.io.send_cs(CS_REQUEST), False)
            # A CYCLE WE READ NOTHING IN ENDS THE CLEAN RUN. `_gear_cs` counts
            # packets and this is the only place that sees the gaps between
            # them, so a run that survives here is one the peer's every
            # transmission got through -- which is what a request for the next
            # level is claiming about the channel.
            if (getattr(self.io, 'protocol', None) != spec.Protocol.PACTOR3
                    or self._receive_opportunity is None):
                self._clean_run = 0
            # The IRS owes the ISS a control signal EVERY cycle, decode or no
            # decode -- that is what the reverse channel IS. shrike only ever
            # answered a packet it had decoded, so when the peer's traffic did not
            # resolve it heard nothing back at all, which is indistinguishable
            # from a dead station. Measured against WS8EOC: it took the link with
            # CS3, got silence, and broke in again, repeatedly, for the whole
            # session. "I did not get that, send it again" is a real answer and
            # keeps the link up; saying nothing ends it.
            #
            # AND A CYCLE THE ANSWER SLOT WAS FILLED IN IS NOT A SILENT ONE.
            # This budget counts silence, so what forgives a cycle has to be
            # evidence about the far end -- and the only such evidence this layer
            # is given short of a decode is WHERE a burst was. `note_burst` marks
            # the cycles that carried one inside the band an answer to our own
            # transmission has to fall in; nothing else in the cycle counts,
            # however loud.
            #
            # PRESENCE MUST NOT DO IT. `note_peer_heard` identifies
            # nobody -- it says so in its own first line -- and the two stations
            # it could be call for opposite actions: the peer we are asking to
            # keep transmitting, and an occupant we should be yielding to. Read
            # here it kept a dead link alive on a third station's energy ten
            # times over in one session (KB5LZK, 2026-08-28), on cycles the grid
            # reported as empty or as bursts outside the answer band, never
            # inside it. It keeps the two decisions
            # its own docstring claims -- the connect budget and the
            # yield-and-listen premise, both questions about the air -- and it no
            # longer forgives this one, which is a question about the far end.
            #
            # MEASURED against WS8EOC on 2026-08-18, 7101500 kHz, the clamped arm.
            # The link went down in hold cycle 28, and eight of the nine cycles
            # the budget was spent on carry an `fsk` or `detect` line; the
            # operator could hear the gateway still calling minutes after we had
            # unkeyed. What those cycles wrote to disk settles what it was. Each
            # capture in data/evidence/3a865293db47ec97e597a0844ec32129167daee599fb6c812081bd6d055beb59 holds one burst of about a
            # second at 1400/1600 Hz keyed 200 Bd on the idle byte, and hold_08,
            # hold_12 and hold_17 decode CRC-valid off disk as PACTOR-1
            # changeover packets. Not a dialect we lack -- our own protocol at
            # our own speed level, read once in six. Those are the cycles this
            # branch exists to hold open, and a burst of the peer's own packet
            # length answering our own transmission is inside the band by
            # construction; the shape lines that came with them are not what
            # says so.
            #
            # AND THE CONTROL, the 2026-08-15 session, the same gateway on
            # 2026-08-15: 42 hold cycles, WS8EOC's greeting delivered in four
            # pieces at cycles 11, 12, 25 and 33, and thirteen straight cycles
            # between the second and the third with nothing but shape lines in
            # the log. That link lived because the peer was keying 100 Bd and its
            # repeat decoded most cycles, which reset the counter; the only
            # difference on the 18th is that the same gateway keyed 200 Bd and
            # the same reader got one in six. A give-up rule that turns on the
            # read rate is not measuring whether anyone is there.
            #
            # Not while recovering. That branch in `_on_nak` has already spent
            # a reading of the channel to hand it over, and a station that took
            # it would be decoding; forgiving the budget again on anything short
            # of a decode is how both ends of a lost turnaround sit and listen
            # forever.
            #
            # A slot that stays filled ends nothing on its own, and does not have
            # to: the CRC-free lifetime and the caller's --hold bound the session,
            # `RECLAIM_CODEWORDS` ends the strand this branch cannot, and every
            # cycle through here puts the repeat request on the air.
            answered, self._burst_at_anchor = self._burst_at_anchor, False
            self._turn_ack_pending = False  # A quiet repeat request is not the owed ACK.
            # ASKED BEFORE IT IS CHARGED. This budget counts cycles the peer did
            # not answer, and a cycle we never put a request into is not one of
            # them: the seam refuses an instant, not the link, and charging the
            # far end for our own refusal ends links the peer is still serving.
            # AND OUR OWN REFUSAL IS BOUNDED BY THE SAME BUDGET. Forgiving the
            # peer for a cycle we never keyed is right; leaving the link with no
            # bound at all is not, and a seam that refuses is not a passing
            # instant when its reason is standing. `onair.p3_control_refusal`
            # holds "no fresh packet clock" for as long as nothing decodes --
            # which is exactly the case this branch runs in -- so the two
            # conditions feed each other and neither counter would ever move.
            # A station that can hear a peer and cannot key for eight cycles is
            # as done as one hearing nothing; only the reason differs, so the
            # line names the seam rather than the far end.
            answer = CS_REQUEST
            if getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3:
                # The live driver settles occupied failures after its readers;
                # legacy callers already supplied this cycle's burst evidence.
                if self._receive_opportunity is None:
                    self._p3_direct_failures(max(1, (elapsed_ticks + period - 1) // period))
                answer = self._p3_error_reply(count=False)
            emitted = self.io.send_cs(answer)
            return self._cycle_reply_sent(emitted, answer, answered)
        if (self.standing_on_grant or self.entry_pending
                and getattr(self.io, 'robust_entry_from_bridge', False)
                and getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR3):
            # P1 and bridge grants share the form cap. Keep their provenance
            # separate: a bridge grant does not authorize terminal P1 QRT.
            self._service_granted_entry(elapsed_ticks, response_emitted)
            return
        asked, self._upgrade_asked = self._upgrade_asked, False
        owned_grant, self._upgrade_owned_grant = self._upgrade_owned_grant, False
        truncated = self._entry_window_truncated
        partial, self._entry_partial_owned = self._entry_partial_owned, False
        if response_emitted is False and not self._refused_burst:
            # An earlier slot's response cannot erase this entry's silent wait.
            self._rx_this_cycle = False
        if self._rx_this_cycle:
            self._rx_this_cycle = False     # on_rx_cs already answered this cycle
            if self._inflight is not None and not self._refused_burst:
                return                      # ...and the answer WAS a packet
            # EITHER the acknowledgement cleared the last packet and left nothing
            # behind it -- an idle ISS, not a finished one, and the slot still has
            # to be filled (see `_start_next_packet`) -- OR the answer was built
            # and the seam refused it. The suppression itself is right: a cycle
            # whose answer is already on the air owes the peer nothing more, and
            # the next cycle is the one that waits for it. But it reads that off
            # `_inflight` standing, and a REFUSED burst leaves `_inflight`
            # standing too (`_sent` returns ahead of its own bookkeeping). On
            # 2026-09-11 the grant's entry packet was refused by the transmit
            # admission guard at slot 37, and slot 38 was then spent waiting for
            # an answer to a packet that had never been on the air -- one
            # refusal, two slots, at the one moment a gateway was waiting for a
            # consecutive entry sequence. `_on_nak` below puts it back on the air
            # and consumes the flag without spending a retry, because the budget
            # counts air.
        elif self._unanswered_upgrade is not None:
            # The last thing this station did was change the protocol it
            # transmits in, and the peer has not confirmed it. Two ways that ends
            # and they are different findings: silence, and a peer still asking
            # for the entry packet (`note_upgrade_unread`). A cycle that carried
            # the request is not a cycle that carried nothing, so it spends the
            # second count and not the first.
            if asked:
                # A repeated grant is a working reverse channel. It breaks a
                # silent run, but cannot confirm reception of our entry.
                self._unanswered_upgrade = 0
                self._upgrade_bursts = []
                self._unreadable_answers = 0
                if self._inflight is not None:
                    self._inflight.retries = 0
                if owned_grant:
                    self._upgrade_requests += 1
                    self._entry_partial_requests += int(partial)
            elif truncated and not self._refused_burst:
                self._entry_truncated_windows += 1
                mode = "P2" if self.p2_entry_pending else "P1"
                self.io.log(f"entry {mode} reply window truncated -> receive unavailable")
                if self._entry_truncated_windows >= self.cfg.max_retries:
                    self._give_up("entry receive budget exhausted after "
                                  f"{self._entry_truncated_windows} truncated {mode} "
                                  "reply windows")
                    return
            elif not self._refused_burst:
                self._unanswered_upgrade += 1
            self._upgrade_refusals = (self._upgrade_refusals + 1
                                      if self._refused_burst else 0)
            ended = None
            if self._upgrade_requests >= UPGRADE_SILENCE_CYCLES \
                    and self._step_entry():
                return
            # Four repeated grants advance an optional entry rung. The final
            # granted-entry waveform gets `ENTRY_GRANT_CYCLES` requests, not the
            # ordinary retry allowance: VE3KPG was still granting when the old
            # four-request limit made us switch back to P1, and
            # the 2026-09-11 WS8EOC arms measured the old eight-cycle value
            # ending a campaign two cycles short of the only point a gateway
            # was ever seen to react. This is a local budget, not a capability
            # verdict.
            request_limit = (ENTRY_GRANT_CYCLES if self.entry_pending or self._upgrade_granted
                             else UPGRADE_SILENCE_CYCLES)
            if self._upgrade_refusals >= self.cfg.max_retries:
                ended = (f"entry placement budget exhausted after "
                         f"{self._upgrade_refusals} consecutive refused transmissions; "
                         f"no entry was keyed during those cycles")
            elif asked and self._upgrade_requests >= request_limit:
                ended = (f"entry retry budget exhausted (repeated-grant rule, "
                         f"ENTRY_GRANT_CYCLES={ENTRY_GRANT_CYCLES}): it answered "
                         f"{self._upgrade_requests} cycles since the upgrade "
                         f"with {self._upgrade_requests - self._entry_partial_requests} "
                         f"complete grants and {self._entry_partial_requests} partial "
                         f"repeat matches, but no "
                         f"higher-mode entry confirmation was decoded")
            elif not truncated and self._unanswered_upgrade >= UPGRADE_SILENCE_CYCLES:
                ended = (f"silence rule (UPGRADE_SILENCE_CYCLES="
                         f"{UPGRADE_SILENCE_CYCLES}): "
                         + self._upgrade_window_ended())
            if ended is not None:
                # ONE LINE, and it is the finding. This used to log the finding
                # and then let `io.fall_back` print a verdict of its own, which
                # on 2026-08-26 stood directly under it and contradicted it.
                if self.io.fall_back(ended) is not False:
                    self._unanswered_upgrade = None
                    self._upgrade_granted = False
                    self._upgrade_bursts = []
                    self._unreadable_answers = 0
                # A retained entry stays unconfirmed. Repeated grants can
                # still restart its retry wait; they never acknowledge it.
        if self._inflight is not None:
            # No ACK arrived: retransmit. A repeated grant reset the packet's
            # retry count above; this attempt starts its next wait.
            self._on_nak(speed_down=False, answered=False,
                         unavailable=truncated and not asked
                         and (self.entry_pending or self.p2_entry_pending))
            return
        self._start_next_packet()

    def _qrt_placement_ready(self) -> bool:
        return not self._qrt_turn_wait

    def _changeover_sent(self, rendered, seq, inflight, state, goodbye, level, empty_turn, armed):
        if rendered == REFUSED:
            if self._empty_turn_pending:
                self._empty_turn_result('empty CS3 placement refused; ACKing grant')
            self._outbuf[:0] = self._inflight.payload
            self._inflight, self._next_seq = inflight, seq
            self.state, self.said_goodbye = state, goodbye
            self._sl, self._empty_turn_active = level, empty_turn
            self._refused_burst = False
            if self._qrt_pending and self._budget_goodbye:
                # The retry budget already ended this P3 link. Give
                # its QRT one placement opportunity, not another
                # train of CS2 requests after a refused goodbye.
                # Operator-requested closes retain their normal
                # acquisition/fallback and elapsed-time deadline.
                self.goodbye_unplaceable = True
                self.io.log("budget-ended goodbye could not be placed "
                            "-> link down without a repeat request")
                self._finish_disconnected()
                return
            # THE CONTROL THE CHANGEOVER DISPLACED STILL GOES OUT.
            # A cycle that keys nothing withholds the very evidence
            # the placement was refused for wanting: the PACTOR-3
            # reply position is a pair, an EMITTED control phase and
            # a CRC packet phase (`onair._observe_p3_reply_timing`),
            # and the changeover occupies the control slot. So the
            # refusal starves itself -- 0913-2050 refused eleven
            # consecutive cycles with the goodbye owed and 0913-1837
            # eighty-eight, each with the last emitted control ageing
            # out underneath it and no way back. A control is not a
            # changeover: it hands the link to nobody and it is what
            # the IRS owes every cycle anyway, so the seam that
            # cannot place the packet can still answer, and the next
            # decoded frame re-corroborates the pair.
            #
            # CS_ACK ONLY WHERE ONE IS OWED. `armed` marks the
            # CRC-valid packet whose acknowledgement CS3 was meant to
            # replace. With the goodbye owed nothing at the far end
            # may be settled on the way out (and a reclaim has no
            # packet to settle), so those ask for the repeat instead
            # -- which is an answer, and keeps the reverse channel up.
            ack = armed and not self._qrt_pending
            self.io.log("unkeyed changeover refused -> "
                        + ("ACK received packet" if ack else
                           "repeat request holds the reverse channel"))
            # AN INVITATION DOES NOT OUTLIVE ITS PLACEMENT. The peer
            # re-asks on every packet it still wants us to take, so a
            # break-in bit 6 alone pended waits for the next ask;
            # left standing, KB5LZK-30 on 2026-09-23 had it keyed
            # empty into the greeting that followed.
            if (self._breakin_invited and not self._qrt_pending
                    and not self._reclaiming):
                self._breakin_pending = self._breakin_invited = False
            emitted = self.io.send_cs(CS_ACK if ack else CS_REQUEST)
            # A fallback the seam also refused took no air, so
            # the cycle it would have answered stays unanswered.
            return self._changeover_reply_sent(emitted, ack)
        self._refused_cycles = 0
        if (self._breakin_invited and not self._outbuf
                and getattr(self.io, "protocol", None) in (spec.Protocol.PACTOR1,
                                                          spec.Protocol.PACTOR2)):
            self._empty_take_spent = True
        if self._empty_turn_pending:
            self._empty_turn_pending = False
            self._empty_turn_spent = True
            self._empty_turn_active = 'opening'
            self._inflight.empty_turn_recovery = True
            self._empty_turn_result(f'keyed empty CS3 SL{self._sl}')
        self._take_link()

    def _changeover_reply_sent(self, emitted, ack):
        keyed = emitted not in (REFUSED, UNKEYED)
        if ack or self._qrt_pending and not self._qrt_placement_ready():
            self._rx_this_cycle = False
        if ack:
            if keyed:
                self._silent_cycles = 0
                if not getattr(self.io, "defer_rx_close",
                               lambda: False)():
                    self.on_cs_emitted(CS_ACK)
        # A CYCLE THAT PUT NOTHING ON THE AIR IS SPENT, and this
        # seam had no budget that counted them. A refused
        # changeover deliberately costs no retry, because the
        # cycle it gives up is the one that re-acquires the peer
        # -- true while something else keys in it, which is what
        # the fallback above is. Where nothing keys at all it
        # buys nothing: 0913-1556 printed `CHANGEOVER NOT
        # PLACED` for 87 consecutive cycles with a silent peer,
        # no carrier, no retry and no progress, and ended on the
        # hold budget in cycle 347 with the mail stage still at
        # "their turn". `_refused_cycles` is the control seam's
        # own counter and this is the same fact about the other
        # seam.
        #
        # THE GOODBYE IS NOT COUNTED HERE. It has its own
        # decision clock (`GOODBYE_PLACE_TICKS`), deliberately
        # longer than this budget, so that a sign-off is given
        # every chance to reach a peer that is already leaving.
        if keyed or self._qrt_pending:
            self._refused_cycles = 0
        else:
            self._refused_cycles += 1
            if self._refused_cycles > self.cfg.max_retries:
                self._give_up(
                    "the changeover seam refused every cycle")
            return
        # AND WHAT ENDS THIS LINK IS THE PEER'S SILENCE, never
        # our own unplaced changeover. With the control on the
        # air the seam is no longer starving itself, so an
        # unanswered cycle is the same fact about the far end
        # that the ordinary IRS control seam counts below, and it
        # is counted the same way: a burst in the answer band
        # forgives the cycle, a decode clears the count. Ending a
        # link in ten cycles while a peer is still serving it is
        # worse than re-placing the changeover for as long as
        # fresh frames keep arriving -- the caller's hold budget
        # bounds the session either way.
        #
        # THE GOODBYE IS EXEMPT HERE TOO, for the reason it is
        # exempt above: `GOODBYE_PLACE_TICKS` is its clock and is
        # deliberately the longer one, so that a sign-off gets
        # every chance to reach a peer that is already leaving.
        answered, self._burst_at_anchor = self._burst_at_anchor, False
        if ack or self._qrt_pending or self._rx_this_cycle or answered:
            return
        self._charge_irs_silence()
        return

    def _cycle_reply_sent(self, emitted, answer, answered):
        if emitted == REFUSED:
            self._refused_cycles += 1
            if self._refused_cycles > self.cfg.max_retries:
                self._give_up("the transmit seam refused every cycle")
            return
        self._refused_cycles = 0
        if (emitted != UNKEYED and answer == CS_NAK
                and not getattr(self.io, "defer_rx_close", lambda: False)()):
            self.on_cs_emitted(answer)
        if answered and not self._recovering:
            self.io.log("a burst where the answer is due "
                        "-> not counting this cycle")
        else:
            self._charge_irs_silence()
        return

    def _service_granted_entry(self, elapsed_ticks: int,
                               response_emitted: bool | None) -> None:
        """Answer a standing grant with the entry until the peer reads it.

        A grant is reverse-channel activity, never confirmation of entry. The
        peer's own time limit ends its grants; the entry then ends on an empty
        channel (`ENTRY_PEER_QUIET_CYCLES`) or, where other signals fill the
        reply windows, on the undecoded cycles that end a PACTOR-1 link.
        """
        mode = "P2" if self.p2_entry_pending else "P3"
        asked, self._upgrade_asked = self._upgrade_asked, False
        owned, self._upgrade_owned_grant = self._upgrade_owned_grant, False
        partial, self._entry_partial_owned = self._entry_partial_owned, False
        activity, self._entry_activity = self._entry_activity, False
        heard, self._peer_heard = self._peer_heard, False
        observed, self._entry_window_observed = self._entry_window_observed, False
        p1_word, self._entry_p1_word = self._entry_p1_word, False
        occupied = asked or activity or heard or self._burst_at_anchor
        self._burst_at_anchor = False
        unknown = self._entry_window_truncated or self._refused_burst
        quiet = observed and not occupied and elapsed_ticks == 1 and not unknown
        self._entry_quiet_cycles = self._entry_quiet_cycles + 1 if quiet else 0
        self._entry_p1_words = self._entry_p1_words + 1 if p1_word and not asked else 0
        decoded = asked or p1_word or self._rx_this_cycle
        whole = observed and elapsed_ticks == 1 and not unknown
        self._entry_undecoded = self._entry_undecoded + 1 if whole and not decoded else 0
        if asked:
            self._unanswered_upgrade = 0
            self._upgrade_bursts = []
            self._unreadable_answers = 0
            if owned:
                self._upgrade_requests += 1
                self._entry_partial_requests += int(partial)
        elif not unknown and not self._rx_this_cycle:
            self._unanswered_upgrade = (self._unanswered_upgrade or 0) + 1
            if self._unanswered_upgrade == UPGRADE_SILENCE_CYCLES:
                self.io.log(f"granted {mode} entry unanswered, still keying it: "
                            + self._upgrade_window_ended())
        if self.answering_grant:
            # The initial grant answers the announcement. Only subsequent
            # complete P1 grants owned by keyed entries count, once per slot.
            granted = (asked and owned and self._entry_p1_current and not p1_word
                       and not unknown and not partial and elapsed_ticks == 1)
            self._entry_grants = self._entry_grants + 1 if granted else 0
            if (self.entry_watch is not None and not self.answering and not self.terminal_pending
                    and not self._p3_entry_confirmed and self.entry_watch(self._entry_grants, self.payload_ledger)):
                self.on_host_disconnect()
                self._start_next_packet()
                return
            self._turn_entry_phase(asked and owned and not partial)
        packet = self._inflight
        if packet is not None and packet.sent_at_level >= 3:
            if self._step_entry():
                return
            if self.io.fail_down_entry() is not False:
                self._unanswered_upgrade = 0
                self._upgrade_granted = True
                self._upgrade_bursts = []
                self._unreadable_answers = 0
                if self._inflight is None:
                    self._start_next_packet()
                else:
                    self._on_nak(speed_down=False, answered=False)
                return
        if self._entry_quiet_cycles >= ENTRY_PEER_QUIET_CYCLES:
            self.io.log(f"granted {mode} entry: {self._entry_quiet_cycles} consecutive "
                        "reply windows observed whole and empty -> link failure")
            contact_ended(self, 'granted entry: peer observed quiet')
            self._finish_disconnected()
            return
        if self._entry_undecoded >= P1_LINK_TIMEOUT_CYCLES:
            self.io.log(f"granted {mode} entry: {self._entry_undecoded} consecutive "
                        "reply windows with nothing decoded -> link failure")
            contact_ended(self, 'granted entry: nothing decoded')
            self._finish_disconnected()
            return
        if (self._entry_p1_words >= UPGRADE_SILENCE_CYCLES and self.io.fall_back(
                f"the peer answered {self._entry_p1_words} consecutive entries with "
                "PACTOR-1 control words and no grant") is not False):
            self._unanswered_upgrade = None
            self._upgrade_granted = False
            self._upgrade_bursts = []
            self._unreadable_answers = 0
            if self._inflight is None:
                self._start_next_packet()
            else:
                self._on_nak(speed_down=False, answered=False)
            return
        if self._upgrade_requests >= UPGRADE_SILENCE_CYCLES and self._step_entry():
            return
        answered, self._rx_this_cycle = self._rx_this_cycle, False
        if answered and response_emitted is not False and not self._refused_burst:
            return
        if self._inflight is None:
            self._start_next_packet()
        else:
            packet = self._inflight
            # Preserve counter and field. The renderer selects the same entry
            # packet; _sent owns admission and never credits application bytes.
            packet.retries = 1
            self._sent(self.io.send_packet(packet.sl, packet.payload, packet.status))

    # -- ISS engine -------------------------------------------------------
    def _start_next_packet(self, breakin: bool = False) -> Optional[int]:
        """This cycle's data packet -- with an empty field if that is all we have.

        HAVING NOTHING TO SAY IS NOT A REASON TO STAY SILENT and leave the peer
        transmitting. PACTOR is cycle-synchronous: the IRS reads our packet at a
        fixed offset in a slot it computes from its own clock and does not look
        elsewhere for it, so "a skipped cycle presents the responder with an empty
        packet slot" (pactor1-timing.md §8.1) -- it scores a failed packet
        and spends the cycle running its timing-recovery estimator on noise.

        So an idle ISS sends an IDLE PACKET: an ordinary data packet whose field
        the renderer pads out with 0x1E and the far end strips again, advancing
        the mod-4 counter and acknowledged like any other. That is what a link
        with nothing to carry looks like -- the status byte has a name for it,
        `ptc._status_bytes` reports TRAFFIC or IDLE -- and it is not what a link
        that has ended looks like. So an empty buffer still sends a packet: an ISS
        that transmits nothing leaves `on_cycle`'s IRS branch answering silence.

        The changeover stays the host's to ask for. An empty buffer is not the
        same fact as being finished, and a link that handed the channel back
        between two host writes would spend a turnaround on each of them;
        `on_host_over` is where that decision belongs.

        AN ENTRY PACKET IS THE ONE PACKET WITH NOTHING IN IT ON PURPOSE. While
        `entry_pending` stands the buffer is not touched at all: the field is
        empty so the renderer fills it with `spec.TEMPLATE`, and the data type is
        the one the reference declares over that template rather than the one our
        own text would want. The peer has not acquired the waveform yet, so
        anything the field carried would be bytes offered to a station that
        cannot read them and duplicated behind whatever finally does.

        AND THE DECLARATION IS A PROPERTY OF THE EMPTY FIELD, NOT OF THE ENTRY
        PACKET. `spec.DataType.PMC_ENGLISH` was reached for here because the
        entry packet is where it was first measured, which made this station's
        own idle packet and its own entry packet disagree about what an empty
        field is. In `PIII_Complete_1` they do not: all fifteen fields the
        reference writes the template into declare 6, at speed levels 1, 3 and 6
        and in three separate runs of them -- the entry packet, six cycles after
        the changeover and eight at the end -- while the traffic between those
        runs declares 4 and 7. Its changeover packet's template field is a
        sixteenth. So the type travels with the template.

        STATUS BIT 5 RIDES A LOADED FIELD WITH SOMETHING BEHIND IT: raised when
        this packet carries application bytes AND the buffer is not empty after
        it, clear otherwise. That is the rule both reference callers fit.
        DL6MAA raises it on its first loaded packet (PIII_Complete_1, 16.613 s,
        0x33, a full 59-byte SL3 field), holds it through every loaded packet to
        44.115 s, and clears it at 47.865 s (0x10) on the partial field that
        empties its buffer; W4DNA raises it on a five-byte speed-level-1 field
        (7101k_234600, 21.185 s, 0x21). Every template-filled field carries it
        clear -- DL6MAA's idle 0x19/0x1a and our own entry's 0x1a -- as do its
        changeover (0x5d) and its QRT (0x98). "The field is exactly full" fits
        both tapes equally and is not taken: neither tape separates the two, and
        this one is what the bit says it is, a stream still coming.

        Bit 5 requests a long cycle whenever more bytes remain after this
        packet. It does not require a full long field to be queued: DL6MAA's
        SL5 field at 44.115 s asks with only 459 bytes left. All six P3 levels
        can now render the grant, including the 36-byte SL1 long field.

        NEVER IN PACTOR-1, whose status byte spends bits 4 and 5 on the
        capability declaration and whose link has no long cycle (the 0x21 arms
        are the measured cost); `payload_bytes_override` is what says the link is
        in it.
        """
        if breakin:
            # BEFORE the field is chunked. A changeover packet gives its head to
            # the CS3 codeword, so its field is a different size from an ordinary
            # packet's -- and which size depends on the protocol the io is about
            # to render it in, which this layer does not know and the io may
            # change on being told (`ptc.PtcHost.breakin_now`).
            self.io.breakin_now()
        pending_trial = self._p3_next_trial_from
        cs5_opening = self._p3_cs5_opening
        self._p3_next_trial_from, self._p3_cs5_opening = None, False
        trial = (pending_trial is not None and not breakin
                 and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                 and self.role == ISS and self._sl > pending_trial)
        n, chunk, status, qrt, entry = self._next_packet(
            breakin, payload_bytes=(min(self._payload_bytes(),
                                        self._payload_bytes(level=pending_trial))
                                    if trial and self._parity_trial_cut() else None))
        del self._outbuf[:n]
        self._next_seq += 1
        self._goodbye_over = None
        self._peer_frame_cycle = False      # a new packet is a new question
        self._inflight = _Packet(status=status, payload=chunk, sl=self._sl,
                                 breakin=breakin, entry=entry)
        if trial and not entry and not qrt:
            self._inflight.trial_from = pending_trial
            self._inflight.cs5_opening = cs5_opening
            self._p3_open_fallback = None
        if qrt or (breakin and self.goodbye_breaks_in and self._qrt_pending
                   and not self._outbuf):
            self._to(State.DISCONNECTING)
        rendered = self.io.send_packet(self._inflight.sl,
                                       self._inflight.payload, status,
                                       breakin=breakin)
        return self._packet_sent(rendered, entry)

    def _packet_sent(self, rendered, entry):
        self._sent(rendered)
        # ON THE AIR, NOT MERELY BUILT. `_entry_keyed` is what tells an unread
        # rung from an uninvited upgrade, and a burst the seam refused left no
        # entry packet anywhere for a peer to have failed to read.
        self._entry_keyed |= entry and rendered != REFUSED
        return rendered

    def _parity_trial_cut(self) -> bool:
        """Whether the next trial holds only the field it climbed from.

        A trial fills its field: 53 of 91 recorded trials padded to the lower
        level's size had the peer take the turn, empty, one packet later, and
        none of 1449 full fields did. The held packet's word shows a trial
        unread, and its return re-cuts it. `p3_cs4_parity` reads a CS4 on an
        even counter as a repeat, which leaves that in doubt: there the
        return must resend the field unchanged.
        """
        return self.cfg.p3_cs4_parity and self._next_seq % 2 == 0

    def next_packet(self, *, climb: bool = False,
                    long: bool = False) -> Optional[tuple[int, bytes, int]]:
        """(sl, payload, status) of the packet the next acknowledgement starts.

        A preview: nothing is taken from the buffer or the counter. The keying
        seam renders it behind our own carrier so that the answer to the
        peer's next control word is a selection rather than a render. `climb`
        previews it one level up, as a CS4 would start it; `long` cuts it to
        the long field, as a CS6 from the short cycle would start it.
        """
        if self.state != State.CONNECTED or self.role != ISS or self.entry_pending:
            return None
        level = min(self._top, self._sl + 1) if climb else self._sl
        if level == self._sl and climb:
            return None
        cut = self._sl if self._parity_trial_cut() else level
        long = long or None
        _, chunk, status, _, _ = self._next_packet(
            False, payload_bytes=(self._payload_bytes(level=cut, long=long)
                                  if climb or long else None), long=long,
            preview=True, level=level)
        return level, chunk, status

    def turn_packets(self) -> list[tuple[int, bytes, int]]:
        """(sl, payload, status) of the packet each answer to our changeover
        starts: an acknowledgement keeps the turn's level, a CS4 opens it at
        SL3 or one level up. A preview, as `next_packet`, for the keying seam to render behind
        the changeover's own carrier."""
        packet = self._inflight
        if (self.state != State.CONNECTED or self.role != ISS or self.entry_pending
                or packet is None or not packet.breakin
                or getattr(self.io, "protocol", None) != spec.Protocol.PACTOR3):
            return []
        # The acknowledgement drops the long cycle before the turn's first
        # packet is cut (`_on_ack`), and a CS4 climbs one level from SL3 up.
        opened = (min(3, self._top) if self._sl < min(3, self._top)
                  else min(self._top, self._sl + 1))
        return [(level, *self._next_packet(
                    False, payload_bytes=self._payload_bytes(level=level, long=False),
                    preview=True, level=level, long=False)[1:3])
                for level in dict.fromkeys((self._sl, opened))]

    def next_breakin_packet(self, payload_bytes: int) -> Optional[tuple[bytes, int]]:
        """Preview the turn's counter-zero field without changing ARQ state."""
        if (self.state != State.CONNECTED or self.role != IRS or self.entry_pending
                or not (self._breakin_pending or self._outbuf or self._qrt_pending)):
            return None
        _, chunk, status, _, _ = self._next_packet(
            True, payload_bytes=payload_bytes, seq=0, preview=True)
        return chunk, status

    def _next_packet(self, breakin: bool, *, payload_bytes: int | None = None,
                     seq: int | None = None, preview: bool = False,
                     long: bool | None = None, level: int | None = None
                     ) -> tuple[int, bytes, int, bool, bool]:
        entry = self.entry_pending and self.entry_variant != "data"
        acquiring = entry or self.p2_entry_pending
        n = (0 if acquiring or self._tail_released and not breakin
             else self._payload_bytes(breakin) if payload_bytes is None else payload_bytes)
        fit = getattr(self.io, 'payload_count', None)
        if n and fit is not None:
            selected = fit(bytes(self._outbuf), n, breakin=breakin, long=long)
            if selected is not None:  # older seams may leave the policy unimplemented
                if not isinstance(selected, int) or not 0 <= selected <= len(self._outbuf):
                    raise ValueError('invalid original-character field count')
                n = selected
        chunk = bytes(self._outbuf[:n])
        drained = len(self._outbuf) <= n
        # The QRT is its own packet, built only once the peer has acknowledged
        # the last of the data: "If any text is still in the transmit buffer,
        # this is first transmitted, then the PTC starts the QRT sequence"
        # [PTC-IIIusb 4.1 6.37]. Data riding the QRT reaches the far host in the
        # cycle its link goes down, and ptc-go stops reading as soon as `L`
        # shows that. (A PACTOR-1 QRT's field is the link address in any case.)
        # A PACTOR-1 break-in only takes the link: no SCS station on tape puts
        # the QRT bit on one, and every recorded gateway QRT is an ordinary
        # packet from the sending station (onair-0917-0900, onair-0918-1411,
        # onair-0917-0845). hf reads one on a break-in as a QRT of invalid
        # length. A PACTOR-3 data-free QRT changeover is acknowledged by stock
        # gateways, so it stays. PACTOR-2 takes the PACTOR-1 rule: no stock
        # changeover body on file carries bit 7, and the empty one KC0TPS and
        # VE3KPG key (1e 1e 1e, status 0x00) is what ours becomes.
        protocol = getattr(self.io, "protocol", None)
        qrt = (not self._outbuf and self._qrt_pending and not entry
               and not (breakin and protocol in (spec.Protocol.PACTOR1,
                                                 spec.Protocol.PACTOR2)))
        wants_long = (self.cfg.long_cycle
                      and self.payload_bytes_override is None and not entry
                      and not breakin and not qrt
                      and bool(chunk) and not drained)
        # PACTOR-2 sets bit 5 exactly when more than one long field at the
        # packet's level waits behind it, whatever the cycle: 36 bytes at SL1
        # and behind a changeover body, 76 at SL2, 156 at SL3. It fits every
        # stock P2 packet on file (W6IDS, KC0TPS, VE3KPG, 2026-12-07/08), the
        # sharpest being KC0TPS at SL2 clearing it with 70 behind after setting
        # it with 84 (test_p2_bit5_1208.py).
        if protocol == spec.Protocol.PACTOR2:
            sl = 1 if breakin else self._sl if level is None else level
            wants_long = (self.payload_bytes_override is None and not entry and not qrt
                          and len(self._outbuf) - len(chunk) > P2_LADDER.long_frame(sl))
        # AND BIT 6 DOES NOT RIDE THE ASK FOR A WAVEFORM. A PACTOR-1 packet
        # carrying both the capability bits and the changeover request gives the
        # peer two things to act on and the turn is the cheaper one: VE3KPG,
        # September 13, took the channel in PACTOR-1 off our very first 0x71 --
        # "GRID REVERSED -> IRS" on packet #1 -- and no entry packet was ever
        # keyed. The run before it, announcing with bit 6 clear, drew a read
        # entry after twenty keyings. That arm flew `--p1-grant-only`, which is
        # what `io.asking_for_a_grant` is narrowed to; an ordinary PACTOR-1 link
        # still offers the turn, because an ISS with a drained buffer has no
        # other way to end its over.
        # AND NOT ON AN ENTRY THE PEER HAS NOT READ: an entry still pending is an
        # entry nothing has answered, and handing the link over on it asks a
        # station that cannot yet read us to take the channel.
        hand_over = (drained and self._over_pending and not qrt and not entry
                     and self._empty_turn_active != 'opening'
                     and not self.entry_pending and not self.p2_entry_pending
                     and not self.io.asking_for_a_grant)
        # ONCE IN PACTOR-3, on the packet that drains the over. The SCS
        # reference ISS idles at 0x19/0x1a with bit 6 clear and its IRS breaks
        # in when it has an answer; ours held it up on every idle, 0x58-0x5b.
        # A PACTOR-1 over keeps it standing (`test_breakin`'s waiting peer).
        # Recovery also keeps inviting until the peer's CS3 takes the turn.
        if hand_over and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3:
            hand_over = (self._empty_turn_active == 'return'
                         or self._idle_trial_offer or not self._over_offered)
            if not preview:
                self._over_offered = True
        # A PACTOR-2 field is 8-bit ASCII even when empty: every stock idle
        # and changeover body on file declares type 000 (W6IDS, KC0TPS,
        # VE3KPG, 2026-12-07/08).
        status = spec.status_byte((self._next_seq if seq is None else seq) % SEQ_MOD,
                                  data_type=(spec.DataType.PMC_ENGLISH
                                             if not chunk and protocol != spec.Protocol.PACTOR2
                                             else spec.DataType.ASCII_8BIT),
                                  long_cycle_request=wants_long,
                                  changeover_request=hand_over,
                                  qrt=qrt)
        return n, chunk, status, qrt, entry

    def _sent(self, rendered: Optional[int]) -> None:
        """Hold the accounting to what the RENDERER carried, not to what we cut.

        A seam that cannot build the field it was handed truncates it and says
        nothing: `ptc.PtcHost.send_packet` falls through to the short renderer
        when the peer has no long-cycle method, `placement.link_packet` cuts a
        276-byte field to the short path's 59, and the ISS then settles all 276
        on the acknowledgement of the 59. Measured on the audio harness at
        PACTOR-3: 217 bytes removed from the middle of a mail stream, no error
        anywhere in the link layer, and the B2F session died on framing several
        blocks later.

        SO THE BYTES GO BACK, at the front of the buffer and in order, and the
        packet in flight is cut to what was actually on the air. Nothing is lost
        and nothing is delivered twice -- the next packet carries the remainder.
        Refusing outright would be the other answer; it is not taken, because the
        seam that truncates is a defect of ours and the peer is owed the bytes
        either way.

        A REFUSAL IS THE OTHER THING THE SEAM CAN SAY, and it is a statement
        about the air rather than about the field: nothing went out, the packet
        in flight is untouched, and `on_cycle` owes it no retry.
        """
        self._refused_burst = rendered == REFUSED
        if self._inflight is not None:
            self._inflight.offered = True
        if self._refused_burst:
            return
        if self._unanswered_upgrade is not None:
            self._upgrade_reply_owed = True
        self._refused_cycles = 0            # the seam keyed: it is not stuck
        if self._inflight is not None:
            packet = self._inflight
            if (getattr(self.io, "protocol", None) == spec.Protocol.PACTOR1
                    and (keyed := getattr(self.io, "p1_packet_keyed", None)) is not None):
                packet.p1_keyed = keyed(packet)
            if packet.sent_sl != packet.sl:
                packet.sent_sl = packet.sl
                packet.sent_at_level = 0
                packet.stall_repeats = 0
            packet.sent_at_level += 1
            if getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3:
                self.p3_keyed += 1
                packet.p3_request = self.p3_tx_request(packet.status)
                packet.p3_ack = self._p3_ack_next
                if not packet.status & spec.STATUS_QRT:
                    self._p3_non_qrt_seq = packet.seq
                if self._p3_tx_phase and (packet.uninvited
                                          or packet.entry and self.answering_grant):
                    packet.either_ack = True
        if self._inflight is not None and self._inflight.status & spec.STATUS_QRT:
            self.said_goodbye = True
            self._disconnect_ticks = None
            if getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3:
                self._qrt_keyed = self._inflight
        elif (self._inflight is not None and self._inflight.breakin
              and self.goodbye_breaks_in and self._qrt_pending and not self._outbuf):
            # The goodbye's first leg is on the air with nothing queued behind
            # it: its teardown clock runs from here, as a QRT's would.
            self._disconnect_ticks = None
        if self._inflight is None:
            return
        if self._inflight.cs6_tail_from is not None:
            packet = self._inflight
            packet.cs6_tail_bytes = min(
                len(packet.payload), rendered if rendered is not None else 0,
                packet.cs6_tail_bytes if packet.cs6_tail_bytes is not None
                else len(packet.payload))
            # An ACK cannot distinguish an accepted long field from this
            # shorter copy. Never put its omitted suffix under a new counter.
            return
        if rendered is None:
            return
        short = len(self._inflight.payload) - rendered
        if short <= 0:
            return
        self._outbuf[:0] = self._inflight.payload[rendered:]
        self._inflight.payload = self._inflight.payload[:rendered]
        self.io.log(f"the transmit seam rendered {rendered} of "
                    f"{rendered + short} bytes -- {short} put back at the front "
                    f"of the buffer rather than accounted as delivered")

    def _step_entry(self) -> bool:
        """Advance an explicitly configured entry variant at its keyed-copy limit.

        Keep the packet counter unchanged and hold unacknowledged user bytes.
        A granted entry with a variant left keys three copies of each; other entry
        paths retain their normal retry budget. The template waveform
        follows pactor3.md §17.1; the rung timeout is a local retry policy.
        """
        if not self.entry_pending or self._entry_close_limit \
                or self._entry_rung + 1 >= len(self.cfg.entry_ladder):
            return False
        self._entry_rung += 1
        self._upgrade_requests = 0
        self._entry_partial_requests = 0
        self._entry_partial_owned = False
        if self._inflight is not None:
            self._next_seq -= 1
            self._inflight = None
        self.io.log(f"entry form unconfirmed -> keying the '{self.entry_variant}' entry")
        self._start_next_packet()
        return True

    def _on_ack(self, *, cycle_command: bool = False, plain_ack: bool = True,
                unsettled: Optional[int] = None) -> None:
        if (self._inflight is None and self._goodbye_over is not None
                and getattr(self.io, "protocol", self._ladder.protocol)
                == spec.Protocol.PACTOR1):
            # D displaced a keyed idle, but its ACK beat the QRT to the wire.
            # Retire that idle normally and undo requeue_inflight's counter
            # rewind: SCS VE3KPG 09/18 sends idle #2 then QRT #3. Otherwise
            # P1 consumes the ACK toggle with nothing in flight and the QRT's
            # same-counter ACK becomes REQUEST. An unacknowledged idle may
            # still be replaced (K4MSU 08/19); a repeat CS advances nothing.
            self._inflight, self._goodbye_over = self._goodbye_over, None
            self._next_seq += 1
        if self._inflight is None:
            return
        if self._hold_partial_cs6_tail():
            return
        self._settle_p3_unsettled()
        if getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3:
            if self._p3_ack_next is not None:
                self._p3_ack_next = 1 - self.p3_tx_ack
            # A gear word that took such an entry left the alternation open.
            self._p3_ack_after_cs6 = self.role == ISS and (
                cycle_command or self._inflight.either_ack and self._inflight.p3_ack is None)
            self._p3_cs5_count = 0
            # CS4 and CS6 carry the acknowledgement (pactor3.md §7), so the
            # packet was read at its level. VE3KPG 40 m 11-07 took SL2 and SL3
            # by CS4, and the failed SL4 trial fell back past both to SL1.
            self._established_sl = self._inflight.sl
            # The entry's answer has already set the traffic level the peer
            # now expects; the entry copy's own level is acquisition only.
            if plain_ack and not self._inflight.entry:
                self._peer_sl = self._inflight.sl
        self._p3_tx_gear_command = None
        status = self._inflight.status
        if (self._empty_turn_active == 'opening' and not self._inflight.breakin
                and not self._inflight.payload and not status & spec.STATUS_QRT):
            self._empty_turn_active = 'return'
            self._over_pending = True
        if self._inflight.breakin:
            self._handbacks = 0
            self._peer_wants_us_sending = False
            self._p3_data_turn_grant = False
            self._p3_empty_turn_grant = None
        if (self._inflight.breakin and not cycle_command
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3):
            # The old ISS's long cycle places our changeover retries until the
            # peer answers at the short position, but does not authorize long
            # data in the new direction (VE3KPG 09/20).
            self.cycle_long = False
            self.io.log("P3 changeover acknowledged -> short transmit cycle; awaiting peer CS6")
        if self._disconnect_ticks is not None and self._inflight.payload:
            # A queued goodbye must allow forward progress at SL1. Only
            # acknowledged bytes renew its placement budget, never repeats.
            self._disconnect_ticks = 0
            if self._disconnect_id_ticks is not None:
                self._disconnect_id_ticks = 0
        if unsettled is not None:
            self._inflight.unsettled_by = unsettled
            self._inflight.delivery_uncertain = True
            self._inflight.cs5_recut = False
            self._p3_unsettled = self._inflight
        else:
            self._settle(self._inflight)
        if not self._inflight.entry:
            self._entry_keyed = False       # the rung carries: see `_on_nak`
        closing_idle = self._inflight is self._goodbye_over
        self._inflight = None
        if closing_idle:
            self._goodbye_over = None
            # The tick fills this slot, leaving room for text written after D.
            # A CS6 starting a long cycle still has only a short tick here.
            if not self._outbuf and not (cycle_command and self._cycle_long):
                return
        # No gear change on an ordinary ACK. CS4/CS5 command changes in
        # on_rx_cs; _on_nak also bounds an unacknowledged speed-up trial.
        #
        # THE UPGRADE OFFER, and whether it is a decision or a handshake is the
        # io's business rather than this layer's. Unasked it is a decision: what a
        # station can do is what it transmits, so there is nothing to be told and
        # the only question here is WHEN it is safe to stop transmitting PACTOR-1
        # -- which is the moment the PACTOR-1 link is known to be carrying data,
        # not the moment somebody answered the call. Asked, it is half a
        # handshake: the peer's `0x59A` grant reaches `ptc.PtcHost` and comes back
        # through here as this acknowledgement, carrying the answer with it.
        # WHICH protocol to move to is `io.upgrade`'s either way.
        #
        # An acknowledged data packet is exactly that evidence and the connect
        # answer is not: the answer is a verdict on the caller's 200 Bd redundancy
        # section (pactor1-control-signals.md §5) and says only that a station heard the
        # call. A real session bears the ordering out -- PIII_Complete_1 opens with
        # two connect bursts, a CS1 answer at 3.16 s and one more control signal a
        # cycle later, and its PACTOR-3 phase begins after that.
        #
        # Offered on EVERY acknowledgement rather than once, because an upgrade is
        # reversible: a peer that cannot follow is put back in PACTOR-1 by
        # `io.fall_back` when the window above runs out, or by
        # `ptc.PtcHost._follow_peer` once the upgrade has been answered and then
        # contradicted, and the target is ruled out on either path. The next
        # offer is what lets the link try the one after it. `io.upgrade` is a no-op
        # unless the link is in PACTOR-1 with a target left, and it REPORTS
        # whether it moved the link -- a change nobody answers has to be taken
        # back, which is UPGRADE_SILENCE_CYCLES, counted in `on_cycle`.
        #
        # AND ONLY WITH SOMETHING TO CARRY, which is what `payload_waiting` says.
        # The acknowledged packet's payload left the buffer three lines up, so an
        # upgrade taken on a drained one is followed by an IDLE packet: the peer's
        # first look at a waveform it has to acquire from nothing is a field of
        # 0x1E fill, and the acquisition is spent on information neither end
        # needed. Every archived session that upgraded did exactly that -- one
        # empty speed-level-3 packet keyed, and the link back in PACTOR-1 a cycle
        # later. WHETHER there is payload is this layer's to report; what to do
        # about it is `io.upgrade`'s, and a rig test overrides it there.
        self._offer_upgrade(payload_waiting=bool(self._outbuf))
        # An acknowledged CHANGEOVER REQUEST is an acknowledged packet and
        # nothing else -- the peer stays the IRS until its own CS3-headed
        # break-in arrives (measured, WS8EOC 2026-08-03; see the module header).
        # Yielding here stranded both ends receiving, so the request simply
        # stands: `_over_pending` keeps bit 6 on every packet until `_give_link`
        # runs from the break-in paths.
        if status & spec.STATUS_QRT:
            protocol = getattr(self.io, "protocol", self._ladder.protocol)
            if (protocol == spec.Protocol.PACTOR3
                    and status & spec.STATUS_SEQ == self._p3_non_qrt_seq):
                # This word may acknowledge the earlier content. Only the
                # next counter can establish that the peer read the QRT.
                self._start_next_packet()
                return
            if (getattr(self.io, "p3_qrt_confirm", False)
                    and protocol == spec.Protocol.PACTOR3):
                self.terminal_confirm_started = True
                self._terminal_confirm_pending = True
                self._terminal_confirm_emitted = False
                self._terminal_confirm_ticks = 0
                # The marker is the packet after the QRT: the other request bit
                # and the other word, as counter zero is followed by header bit
                # one and CS2. A repeated QRT ACK is then not its confirmation.
                self._terminal_header = 1 ^ self.p3_tx_request(status)
                self._terminal_confirm_seq = (self._terminal_header if self._p3_ack_next is None
                                              else self._p3_ack_next)
                self._sl = 1
                self._cycle_long = False
                self._cycle_request = None
                self._cycle_command_emitted = False
                self._subtick = 0
                self._rx_this_cycle = False
                self.io.log("QRT acknowledged -> waiting for P3 terminal marker confirmation")
            else:
                self.goodbye_acked = True
                self._finish_disconnected()
        elif (self._outbuf or self._over_pending or self._qrt_pending
              or self._p3_unsettled is not None):
            # A provisional last field still needs the next counter's reply;
            # draining the queue cannot leave it with no packet to answer.
            # The next packet goes out in the cycle this acknowledgement arrived
            # in, which is the slot the peer is already timing us against. An
            # IDLE with nothing left to settle belongs to the cycle tick;
            # chaining it here would let an idle link answer its own ACKs.
            self._start_next_packet()

    def _settle(self, packet: _Packet) -> None:
        self._note_p3_taken()
        self.tx_acked_bytes += len(packet.payload)
        self._buffer_raw = max(0, self._buffer_raw - len(packet.payload))
        self.io.wire_confirmed(len(packet.payload))
        self.io.payload_confirmed(self.payload_ledger.settle(len(packet.payload)))
        self.io.buffer(self._buffer_raw)
        self.acked += 1
        self.io.acknowledged(self.acked)

    def _note_p3_taken(self) -> None:
        self.p3_taken += getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3

    def note_entry_candidate(self) -> None:
        """A first P3 answer head after our entry, not yet corroborated."""
        packet = self._inflight
        if (self.cfg.p3_entry_candidate_cycles and self.entry_pending
                and packet is not None and packet.entry and not packet.candidate_extended):
            # Once per entry: a run of false candidates must not hold the
            # entry on the air past this budget.
            packet.candidate_extended = True
            packet.retries = min(packet.retries,
                                 self.cfg.max_retries - self.cfg.p3_entry_candidate_cycles)

    def _settle_p3_unsettled(self) -> None:
        packet, self._p3_unsettled = self._p3_unsettled, None
        if packet is not None:
            self._settle(packet)

    def _repeat_cs6_tail(self, *, echo: bool = False) -> None:
        """Same-counter retry, always at the negotiated packet length.

        A partial copy is safe to repeat, but its ACK cannot settle the original
        field: the IRS may have discarded it as a duplicate of the long copy.
        Keep the complete original rather than enqueue its suffix. Exhausting
        the diagnostic budget is not evidence that the application failed:
        WS8EOC 20261205 sent FF two short slots later. Keep answering until a
        peer changeover, within the normal silence/refusal budgets and without
        spending a new counter.
        """
        packet = self._inflight
        if not echo:
            # A copy not answered by a decoded CS6 breaks the run of echoes.
            packet.cs6_tail_echoes = 0
        if packet.cs6_tail_attempts == P3_CS6_UNSETTLED_REPEATS:
            self.io.log(f"P3 CS6 tail seq={packet.seq} still unconfirmed; "
                        "waiting for peer turn, not closing")
        packet.cs6_tail_attempts += 1
        self.io.log(f"P3 CS6 tail seq={packet.seq}: short retry "
                    f"{packet.cs6_tail_attempts}, "
                    f"{len(packet.payload)}B retained unconfirmed")
        # The original tail ends at a character boundary (tail recovery starts
        # only with no queued suffix). Every shorter possible accepted copy
        # must also end there: parking a bare SB would swallow the later FQ.
        keep = self.payload_ledger.boundary_before(
            min(len(packet.payload), self._payload_bytes(level=packet.sl)))
        self._sent(self.io.send_packet(packet.sl, packet.payload[:keep], packet.status))

    def _release_cs6_tail(self) -> None:
        """Move past a tail the peer keeps answering as a duplicate, crediting nothing.

        The next counter is an idle, so a peer that held the field breaks in
        with its reply. The field stays unconfirmed and outstanding to the host,
        and later writes wait for the peer's turn rather than follow a field
        the peer may lack; the changeover retains both, as it does a tail.
        """
        packet = self._inflight
        self.io.log(f"P3 CS6 tail seq={packet.seq}: {packet.cs6_tail_echoes} CS6s "
                    f"over our retries -> next counter, "
                    f"{len(packet.payload)}B retained unconfirmed")
        self.retain_unconfirmed('P3 CS6 tail answered as a duplicate')
        self.payload_ledger.hold()
        self._inflight = None
        # The CS6 stays the standing grant: more of them over the idle are held
        # repeats, not new toggles.
        self._cs6_held = 0
        self._tail_released = True
        self._start_next_packet()

    def _hold_partial_cs6_tail(self) -> bool:
        """Refuse ambiguous credit while keeping the peer's reply path open."""
        packet = self._inflight
        if (packet is None or packet.cs6_tail_from is None
                or packet.cs6_tail_bytes == len(packet.payload)):
            return False
        self.io.log(f"P3 CS6 tail seq={packet.seq}: reply to "
                    f"{packet.cs6_tail_bytes or 0}/{len(packet.payload)}B "
                    "cannot confirm the original field")
        self._repeat_cs6_tail()
        return True

    def _restore_cs6_unsettled(self, held: _Packet) -> None:
        """The CS6 did not take `held`: key it again, byte for byte, on its own cycle.

        Never re-cut: a peer that did take the counter drops a true duplicate.
        Back on the cycle the packet was cut for, because the peer repeating
        CS6 may be asking for a change it never saw us make.
        """
        self._p3_unsettled = None
        self._p3_ack_after_cs6 = False
        self._outbuf[:0] = self._inflight.payload
        self._next_seq -= 1
        self.cycle_long = not self._cycle_long
        self._cs6_held = 0
        self._inflight = self._cs6_restored = _Packet(
            status=held.status, payload=held.payload, sl=held.sl,
            sent_sl=held.sent_sl, delivery_uncertain=True,
            trial_from=held.trial_from, cs4_repeats=held.cs4_repeats)
        self.io.log(f"P3 repeated CS6 x{P3_CS6_UNSETTLED_REPEATS}: the CS6 did not "
                    f"take seq={held.seq} -> {len(held.payload)}B again, "
                    f"{'LONG' if self._cycle_long else 'short'} cycle")
        self._sent(self.io.send_packet(held.sl, held.payload, held.status))

    def _p3_unkeyed_ack(self) -> None:
        """A CS1/CS2 answering a cycle we never keyed: the peer's awaited counter.

        It is the parity of the packet before ours, so ours is not acknowledged.
        """
        self._rx_this_cycle = True
        packet = self._inflight
        awaited = (packet.seq - 1) % SEQ_MOD
        self.io.log(f"P3 CS{1 + awaited % 2} on a cycle seq={packet.seq} was never "
                    f"keyed: the peer awaits counter {awaited}; not an acknowledgement")

    def _offer_upgrade(self, payload_waiting: bool) -> bool:
        if not self.io.upgrade(payload_waiting=payload_waiting):
            return False
        self._reset_upgrade()
        # The first packet in the new mode is the next packet: the counter goes
        # on and the request phase is opposite the last PACTOR-1 header (AA is
        # 1, 55 is 0). The peer looks for that phase's header. A 200 -> 100 Bd
        # order reverses the header against the counter.
        self._p3_tx_phase = self._entry_phase
        if self._p3_tx_phase:
            self.io.log("PACTOR-1 header phase reversed -> entry request phase reversed")
        return True

    def _reset_p3_trial(self) -> None:
        self._p3_next_trial_from = self._p3_open_fallback = None
        self._p3_cs5_opening = False
        self._p3_cs4_last = False

    def _reset_upgrade(self) -> None:
        """Reset acquisition budgets after either P1 or robust P2 entry."""
        self._reset_p3_trial()
        self._upgrade_granted = False
        self._unanswered_upgrade = self._upgrade_requests = 0
        self._entry_grants = 0
        self._entry_reply_credits.clear()
        self._entry_partial_requests = 0
        self._entry_partial_owned = False
        self._upgrade_reply_owed = self._upgrade_owned_grant = False
        self._upgrade_refusals = 0
        self._entry_window_truncated = False
        self._entry_truncated_windows = 0
        self._entry_quiet_cycles = self._entry_undecoded = 0
        self._entry_activity = self._entry_window_observed = False
        self._entry_p1_word, self._entry_p1_words = False, 0
        self._upgrade_bursts = []
        self._unreadable_answers = 0
        self._entry_rung = 0

    def _on_nak(self, speed_down: bool, *, answered: bool = True,
                unavailable: bool = False, max_try: bool = True,
                repeat_request: bool = False, cs6_down: bool = False) -> None:
        """Repeat the packet, with separate silence and speed-up trial budgets.

        THE RETRY BUDGET COUNTS SILENCE, NOT REPEAT REQUESTS, and the two reach
        here by different doors: `on_rx_cs` when the peer asked for the packet
        again, `on_cycle` when nothing came back at all. Only the second is what
        the budget is about -- pactor1-timing.md §4, "on a failed receive
        the caller re-sends the same packet in the next cycle and decrements a
        retry counter". A codeword decoded at zero errors is not a failed
        receive; it is the reverse channel working.

        MEASURED, WS8EOC 2026-08-09. The caller reached the state the module
        header prescribes -- ISS, buffer drained, idle packets with bit 6
        standing, waiting for the gateway's break-in -- and then gave the link
        away on its own. The gateway answered every cycle by repeating its
        codeword, which `ptc._logical_cs` reads as a request (correctly: in
        PACTOR-1 only a CHANGE of codeword acknowledges), nine of those spent the
        budget on a packet with an EMPTY FIELD, and the yield below flipped this
        end to IRS with no break-in on the air. The gateway had never asked for
        the channel, so both ends then held the receiving role and the session
        died -- the same strand the module header records for 2026-08-03,
        self-inflicted from the other side. Nothing was ever at risk: there is no
        information in an idle packet to fail to deliver.
        """
        refused_counter = speed_down
        next_sl = self._sl - 1
        if self._inflight is None:
            # A PACTOR-1 speed change requeues the packet before this runs, so
            # there is nothing to retransmit and the information goes out
            # RE-CHUNKED for the new rate instead -- in this cycle, which is the
            # one the peer asked in. Returning here left the station silent from
            # the first CS4 onward, which is a link that answers nothing.
            self._start_next_packet()
            return
        self._clean_run = 0
        packet = self._inflight
        closing_idle = packet is self._goodbye_over and not self._outbuf
        replace_idle = closing_idle and answered and (
            repeat_request or speed_down or self._p3_cs4_last or packet.cs5_opening)
        if speed_down and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3:
            # A peer-directed ordinary descent re-cuts the pending information.
            # Uncertainty still protects implicit fallback. It cannot veto an
            # explicit ordinary descent, which credits no bytes and retains the
            # omitted suffix ahead of all later queued information.
            if self._p3_data_inflight:
                packet.cs5_recut = True
            # WHY: stock SCS behaviour restarts the plain ACK at CS1 after
            # ordinary CS5, independently of counter and VH.
            # WS8EOC-40 15:23:16Z and K4MSU-40 15:27:29Z both hold c3:
            # their post-descent CS1 accepts its lower copy, then CS2 accepts
            # the next packet. Only an emitted copy adopts this ACK state.
            self._p3_ack_next = CS_ACK
            self._p3_ack_after_cs6 = False
            # Stock SCS behaviour (1217 facts §6): the first, sixth and
            # eleventh CS5 reduce the level; the four intervening requests
            # repeat there. An ACK ends the episode.
            self._p3_cs5_count += 1
            speed_down = (self._p3_cs5_count - 1) % 5 == 0
            max_try = False
            if speed_down:
                # Never up: the IRS asks below the level it still expects.
                self._peer_sl = max(self.cfg.min_sl, min(self._sl, self._peer_sl) - 1)
                next_sl = self._peer_sl
        if (not answered and not self._refused_burst
                and packet.sent_sl is not None
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3):
            # Silence may hide a lost or misread ACK; a later rejection cannot
            # rule out delivery of this copy under the same counter.
            packet.delivery_uncertain = True
        if answered:
            packet.unanswered = 0
            if not unavailable:
                # Counted before a gear change below can reset it. Silence has
                # its own budget: a fade must not spend this one, or the first
                # CS1s of a path coming back would end the link.
                packet.copies += 1
                packet.repeat_requested = True
        if answered and self.cfg.host_error_limit is not None:
            # SCS §6.56: a valid request control resets the error counter. It
            # proves the reverse channel works but acknowledges no payload.
            packet.retries = 0
        if (not speed_down and max_try
                and packet.cs6_tail_from is None
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                and self.role == ISS
                and not packet.entry and not packet.breakin
                and not packet.status & spec.STATUS_QRT
                and packet.trial_from is not None
                and packet.sent_sl == self._sl
                and packet.sent_at_level >= self.p3_max_try
                and self._sl > self.cfg.min_sl):
            # MAXTry bounds only the first packet after CS4. Return to the
            # established speed with the same counter; _sent requeues any suffix.
            # Established traffic instead waits for the IRS's CS5/MAXDown.
            speed_down = True
            next_sl = self._peer_sl = packet.trial_from
            self.io.log(f"P3 MAXTry={self.p3_max_try}: seq={packet.seq} "
                        f"unacknowledged after {packet.sent_at_level} transmissions "
                        f"at SL{self._sl} -> return to SL{packet.trial_from}")
            if self._stock:
                # The next codeword answers the returned packet, not the trial.
                self._p3_tx_gear_command = None
        if (repeat_request and answered and not unavailable and not speed_down
                and not self._refused_burst and self._p3_data_inflight
                and not packet.uninvited and packet.trial_from is None
                and packet.sent_sl == packet.sl == self._sl
                and packet.sent_at_level > 0):
            # Diagnostic count only. WHY: P3SEND/P3SEND2-1217 identify the
            # six-copy unsolicited descent as local, not stock. Facts §5.5/7
            # put MAXDown at the IRS: K4MSU 15:27:29Z TX86-90 answers four
            # CS1s then CS5 on failure five. MAXTry above bounds speed trials;
            # an established ISS repeats until that peer command arrives.
            packet.stall_repeats += 1
        if (not speed_down and not refused_counter
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                and self.role == ISS and not packet.payload
                and not packet.entry and not packet.breakin
                and packet.status & spec.STATUS_CHANGEOVER
                and not packet.status & spec.STATUS_QRT
                and packet.sent_sl == self._sl
                and packet.sent_at_level >= P3_HANDOVER_ATTEMPTS
                and self._sl > self.cfg.min_sl):
            # An accepted idle can establish the speed immediately before a
            # handover stalls. MAXTry no longer applies. Retry the same handover
            # one rung lower; only an actual peer changeover transfers the role.
            speed_down = True
            self.io.log(f"P3 handover recovery: seq={packet.seq} unacknowledged "
                        f"after {packet.sent_at_level} transmissions at SL{self._sl} "
                        f"-> SL{self._sl - 1}")
        if cs6_down:
            # `P3_CS6_DOWN_REPEATS`: a descent as a CS5's is, re-cut and with
            # VH restarted, but no CS5 episode for the ACK state to count.
            speed_down = refused_counter = True
            if self._p3_data_inflight:
                packet.cs5_recut = True
        if speed_down:
            packet.trial_from = None
        if speed_down and self._sl != max(self.cfg.min_sl, next_sl):
            self._sl = min(self._top, max(self.cfg.min_sl, next_sl))
            if (refused_counter
                    and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                    and self.role == ISS and not packet.entry and not packet.breakin
                    and self._retry_level(packet) < packet.sl):
                # WHY: stock SCS behaviour restarts VH at request 0, except
                # at SL1 long where it restarts at 1 (1217 facts §1). Retain
                # the counter and re-cut the same information. Our tapes
                # still show no ordinary odd-counter descent. Their MAXTry
                # returns preserve phase: WS8EOC 18:42:44Z c3 VH11 -> VH9
                # takes CS2. Reset only on a physical level reduction, never
                # for a held CS5, the floor, or a delivery guard's old level.
                request = int(self._retry_level(packet) == 1 and self.cycle_long)
                self._p3_tx_phase = (packet.seq & 1) ^ request
            # A new level is a new question, so the rung budget below starts
            # again on it: a peer walking us down the ladder is the IRS doing
            # its job, not a peer that cannot read us.
            self._inflight.repeats = self._inflight.copies = 0
            self._inflight.stall_repeats = 0
            self.io.log(f"gear down -> SL{self._sl}")
        if replace_idle:
            # The held packet's word rules out delivery of the idle. A CS4
            # can acknowledge it even when charged as a repeat request.
            if repeat_request and not self._p3_cs4_last and self._p3_non_qrt_seq == packet.seq:
                self._p3_non_qrt_seq = None
            self._reuse_p3_counter(packet)
            self._start_next_packet()
            return
        if unavailable and not self._refused_burst:
            pass
        elif not answered:
            refused, self._refused_burst = self._refused_burst, False
            # AND A LEVEL IN THE ANSWER SLOT DOES NOT END A LINK. It used to:
            # `note_unreadable_answer` ended the strand here on the finding that
            # the slot was occupied by something no reader took, and on
            # 2026-09-04 that hung up on WS8EOC over the two loudest windows of
            # the session's own band noise -- one of them 5.1 s BEFORE the
            # gateway granted PACTOR-3, the other 9.9 s after its last codeword,
            # with `0 PACTOR-4`, `0 PACTOR-3`, `0 PACTOR-2` and SCS's own decoder
            # reading nothing on the tape but our three PACTOR-1 packets. A
            # station that cannot name what it heard cannot sign off on it. What
            # the finding does now is hold the cycle (`_burst_at_anchor`), and
            # the ending is the retry budget's below or the operator's.
            # THE BUDGET COUNTS AIR. A cycle whose burst the seam refused --
            # `onair.RadioTx._refused`, and the changeover packet is what
            # reaches it -- put nothing on the channel for the peer to answer,
            # so an unanswered cycle is this station's own doing and not a loss.
            # Charging it spends the strand at the one moment we are trying to
            # get a packet placed.
            # AND OUR OWN REFUSALS ARE BOUNDED BY THE SAME BUDGET, which is the
            # IRS control seam's rule read from the sending side. Forgiving the
            # peer for a cycle we never keyed is right; leaving the link with no
            # bound at all is not, and the two conditions feed each other -- the
            # placement gate refuses for as long as nothing decodes, and nothing
            # can decode while nothing is on the air. 0913-1837 printed
            # `CHANGEOVER NOT PLACED` for 88 consecutive cycles against a peer
            # that had ceded the channel, spent no retry on any of them, and
            # died on the driver's hold budget with the login still in `_outbuf`
            # and no sign-off. A station that holds the link and cannot key for
            # the whole budget is as done as one hearing nothing.
            #
            # THE GOODBYE IS NOT COUNTED HERE, and the changeover seam's reason
            # is the same one: a teardown has its own decision clock
            # (`GOODBYE_PLACE_TICKS`), deliberately longer than this budget, so
            # that a sign-off is given every chance to reach a peer that is
            # already leaving. Spending this on it would end the link at the
            # shorter number and leave the QRT unplaced.
            #
            # AND NOT WHILE THE PEER IS STILL KEYING PACKETS AT US. That budget
            # is a statement about a seam nothing can get past, and a CRC-valid
            # frame in the same cycle is the refutation of it: the reply position
            # the placement wants is re-anchored on exactly those frames
            # (`onair._MasterGrid._observe_p3_reply_timing`), so the refusal is
            # a passing instant rather than a standing reason. This is round 23's
            # rule read from the sending side -- there a control still keyed and
            # the ending became the far end's silence; here nothing keys at all,
            # so the far end's silence IS the count, and the cycles that carried
            # a frame are the ones the changeover gets placed in.
            #
            # AND A CRC FRAME IS NOT THE ONLY WAY TO KNOW THAT. Keying 810 ms of
            # a 1250 ms cycle leaves 365 ms to read the peer's 815 ms packet in,
            # so the frame the budget wants is one our own transmitter makes
            # unreadable -- 0913-2320 fired this one line before the peer's
            # packet reached the ARQ. A burst on the peer's own corroborated
            # raster is the same refutation on the evidence the grid already
            # trusts for it: `onair._MasterGrid.note_peer_bursts` accepts one
            # only inside `MAX_PULL_S` of the comb, and `p3_control_refusal`
            # reads exactly that as "the peer is still transmitting".
            heard, self._peer_frame_cycle = self._peer_frame_cycle, False
            burst, self._peer_raster_burst = self._peer_raster_burst, False
            if getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR3:
                burst = self.peer_qualified
                if self._receive_opportunity is not None:
                    heard = self.peer_qualified
            if self._qrt_pending:
                self._refused_cycles = 0
            elif refused:
                if (heard or burst) and self._inflight.breakin:
                    self._refused_cycles = 0
                else:
                    self._refused_cycles += 1
                    if self._refused_cycles > self.cfg.max_retries:
                        self._give_up("the transmit seam refused every cycle")
                        return
            # A goodbye spends no retry on a cycle the peer was read sending
            # at us: it is there, and the QRT goes out again.
            if not refused and not (self._qrt_pending and heard):
                self._inflight.retries += 1
            exhausted = (not refused and self._charge_host_air_error()
                         if self.cfg.host_error_limit is not None
                         else self._inflight.retries > self.cfg.max_retries)
            # An empty standing request can still be ceded late: 0913-2143's
            # gateway ceded twelve cycles on, past this budget. Only a turn
            # granted with data ends its opening on the ordinary retry limit.
            exhausted = exhausted and not (
                getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                and self.unconfirmed_breakin and self._p3_crc_wait_ticks
                and not self._p3_data_turn_grant)
            if getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR1:
                # Standing rule: packet tries cannot terminate an opening;
                # stock reference facts (12-12) §7 counts only undecoded cycles to 70.
                exhausted = (exhausted and self.said_goodbye if self._qrt_pending
                             else self.p1_link_lost)
            # One silent window buys the idle a repeat. A second, or the
            # end of the retry budget, leaves this slot for the goodbye.
            if closing_idle and (packet.unanswered or exhausted):
                self._reuse_p3_counter(packet)
                self._start_next_packet()
                return
            if exhausted:
                # A silent peer is more often a turnaround we lost than a dead
                # link: if our changeover ACK or the peer's CS3 went missing, both
                # ends now believe they are the ISS and both transmit, so neither
                # can hear the other. Yielding once breaks that deafness -- if the
                # peer really did take the link its packets arrive and the session
                # resumes. If nothing arrives, the IRS side gives up below.
                #
                # DEAFNESS IS THE WHOLE PREMISE, which is why the branch sits
                # under the silence rather than beside it -- and why it asks
                # whether the premise holds. A station we cannot hear because it
                # is transmitting is on the air for 0.96 s of every 1.25; a
                # station that is not there is not.
                #
                # AND THE PREMISE IS ABOUT WHAT THE PEER SENT, NOT ABOUT OUR OWN
                # COUNTER. This asked `note_peer_heard` -- somebody is keying,
                # identified as nobody -- which is true of the peer answering us
                # correctly every cycle, of a third station, and of our own T/R
                # tail. So the handover fired on this end's retries with nothing
                # from the far end asking for the channel, and a handover is a
                # statement about the far end.
                #
                # WS8EOC, 2026-08-26, measures the cost of yielding without that.
                # The gateway sent `0x59A` at zero bit errors on
                # thirty-six consecutive cycles and never once keyed a data
                # packet: it held the receiving role for the whole session. The
                # yield fired anyway, `reverse` rotated the transmit anchor by
                # its correct 840 ms into a role the peer had not agreed to, and
                # this station's 120 ms codeword then landed 69 ms in FRONT of
                # the gateway's answer instant for five cycles. Five of the
                # twenty codewords we transmitted over that session are on the
                # far side of this line. The rotation was right; the role was
                # not.
                #
                # WHAT COUNTS INSTEAD is `_peer_asked_for_channel`: a CRC-valid
                # data packet while this end also holds the sending role. That
                # is the stranded-ISS signature and nothing else produces it --
                # an IRS sends one control signal a cycle and no packets. A CS3
                # never reaches here at all; `on_rx_cs` yields on it the instant
                # it decodes, which is the other half of the same rule.
                #
                # RIG AUDIO SHOWED THIS BEFORE ANY LOG DID: we acted as though
                # the flow direction had reversed with nothing on the
                # channel. Two of the four sessions that reached a peer on
                # 2026-08-14 changed over on nothing at all:
                # rig-session-20260814-211344 yielded after nine straight
                # `HOLD n RX (quiet)` cycles, having heard nothing since the
                # connect, and -212300 after nine of its own. Both had repeated
                # packet #1 nine times; neither peer transmitted again; both
                # sessions then spent their remaining budget sending 120 ms
                # codewords into an empty channel and died 10 and 6 cycles
                # later, the counter still at #1. A yield is a handover of the
                # channel and there was nothing to hand it to.
                #
                # The evidence is spent by the yield, so it is consumed under
                # the guard rather than beside it. A station already recovering
                # reaches this line only behind a host QRT -- the goodbye has to
                # go out as the ISS -- and that path aborts below on the same
                # silence, so the flag it leaves standing is torn down with the
                # link. Recovery itself ends only at a CRC-valid packet, which
                # is presence of the strongest kind and re-arms this branch on
                # its own account; shape-only energy heard while listening
                # cannot end a recovery and so can never carry into a second
                # handover.
                if (not self._recovering and self._peer_asked_for_channel
                        and not self._p3_data_turn_grant):
                    self._peer_asked_for_channel = self._peer_heard = False
                    self.io.log("max retries, and the peer sent a data packet "
                                "of its own while we held the sending role "
                                "-> yield the link and listen")
                    self._recovering = True
                    self._silent_cycles = 0
                    self._yield_link()
                    return
                # SINCE THE LINK CAME UP, not "on the channel". `_peer_heard` is
                # cleared at the CONNECTED transition and by the yield above --
                # not by `_yield_link`, which serves the acked break-ins too and
                # is reached from the very decode that sets it. So this branch
                # knows only that nothing has been heard within the link -- the
                # gateway may have answered the call minutes earlier in the same
                # session. An operator reads "nothing on the channel" as an
                # empty frequency and a reason to QSY.
                #
                # AND THE DECLINED HANDOVER IS A LINE RATHER THAN AN ABSENCE.
                # `_peer_heard` is not what says it: it is a latch, set by the
                # last thing decoded and read cycles later, and `note_peer_heard`
                # identifies nobody -- reporting it as "the peer" here would make
                # the same claim the trigger just stopped making. What the
                # last branch below can say is that nothing the far end sent
                # asked for the channel, so there is nothing to hand it to; the
                # first says the opposite, and neither claims an empty channel.
                self._peer_heard = False
                if self._peer_wants_us_sending:
                    why = ("the peer is still asking us to send, so our "
                           "changeover packet is not being read; yielding "
                           "would hand the channel back to the station "
                           "asking us to take it")
                elif self._recovering:
                    why = "the yield bought nothing"
                else:
                    why = ("nothing the peer sent asked for the channel, so "
                           "there is nothing to hand it to; NOT reversing")
                data_retry = self._p3_data_inflight
                self._give_up(f"max retries ({why})")
                if (data_retry
                        and self.state == State.CONNECTED and self.role == ISS
                        and self._qrt_pending and self._inflight is None):
                    # Exhausting the data budget does not release this slot;
                    # the peer still needs the goodbye at its expected instant.
                    self._start_next_packet()
                return
            if not refused or closing_idle:
                packet.unanswered += 1
                if self._unread_turn_spent(packet):
                    self._handbacks += 1
                    limit = self.cfg.p3_handback_limit
                    if limit and self._handbacks >= limit:
                        self.io.log(f"!! the peer kept counter {self.rx_seq} "
                                    f"through {self._handbacks} bursts of our "
                                    f"changeover and read none of them")
                        self._give_up(f"changeover never read after "
                                      f"{self._handbacks} bursts")
                        if (self.state == State.CONNECTED and self.role == ISS
                                and self._qrt_pending and self._inflight is None):
                            self._start_next_packet()
                        return
                    self._resume_unread_turn(packet.unanswered)
                    return
        elif packet.cs6_tail_from is None:
            # A REPEAT REQUEST COUNTS WHEREVER IT ARRIVES, and the bound below
            # is the only part of it that belongs to an entry packet: the count
            # runs on a PACTOR-1 packet as readily as on a PACTOR-3 one, and
            # `_entry_keyed` is what decides which links the bound applies to.
            #
            # BUT A CS5 IS NOT A HELD CODEWORD. It is the IRS commanding the
            # repeat, the remedy this bound exists for want of, so it leaves the
            # count where it is. KB5LZK-30 0924-1348 answered our first empty
            # bit-6 packet CS5 seventeen times, as it had answered the entry
            # packet six times before reading it, and the bound hung up on a
            # peer answering every cycle.
            if not refused_counter:
                self._inflight.repeats += 1
            # AND A WAVEFORM THE PEER CANNOT READ IS NOT SILENCE EITHER. The
            # budget above is right to forgive a repeat request -- the reverse
            # channel is working -- but a peer that holds its acknowledgement
            # against every packet of a rung it has never taken one packet of
            # is telling us the rung is unreadable, and there is nothing at the
            # other end of that loop. KB5LZK, 2026-09-11: the grant, the entry
            # packet read and answered, then the same counter-3 field keyed 27
            # times against a held CS1. `UNREAD_RUNG_REPEATS` carries the size
            # and why it is not a verdict; `_entry_keyed` carries which links
            # it applies to, which is the ones that asked the question an entry
            # packet asks. An uninvited upgrade keys no entry packet and is
            # bounded by `UPGRADE_SILENCE_CYCLES` instead.
            if (self._entry_keyed
                    and self._inflight.repeats > UNREAD_RUNG_REPEATS):
                self._entry_keyed = False
                why = (f"the peer read the entry packet and then asked "
                       f"{self._inflight.repeats} times for the first PACTOR-3 "
                       f"data packet behind it without acknowledging one")
                if getattr(self.io, "no_p3_fallback", False):
                    self._give_up(f"{why}, and --no-p3-fallback leaves no rung "
                                  f"to retreat to")
                    return
                self.io.fall_back(why, rule_out=False)
                if self._inflight is None:
                    self._start_next_packet()
                    return
        packet = self._inflight
        if packet.cs6_tail_from is not None:
            packet.sl = self._sl
            self._repeat_cs6_tail()
            return
        # Implicit fallback still protects a possibly delivered larger field.
        sl = self._retry_level(self._inflight)
        if sl != self._inflight.sl:
            self._inflight.cs4_repeats = 0
        self._inflight.sl = sl
        # A repeat of the CHANGEOVER packet is still a changeover packet -- "a
        # repeat of the BK packet is requested with CS2" -- so the head goes with
        # it. Retransmitting it as an ordinary frame would leave the peer, which is
        # still the ISS until it decodes one, with nothing to yield to.
        self._sent(self.io.send_packet(  # retransmit
            self._inflight.sl, self._inflight.payload, self._inflight.status,
            breakin=self._inflight.breakin))

    def _retry_level(self, packet: _Packet) -> int:
        """Preserve a possibly delivered field because duplicates discard its bytes.

        Implicit fallback keeps the larger field when an answer may be lost.
        An explicit ordinary CS5 authorizes a physical re-cut: `_sent` retains
        its suffix, and the receiver tracks delivered overlap across that cut.
        """
        # Before the first keying, the peer has no copy whose bytes a cut
        # could change under this counter.
        if (getattr(self.io, "protocol", None) != spec.Protocol.PACTOR3
                or not packet.delivery_uncertain or packet.sent_sl is None
                or packet.cs5_recut
                or self._sl >= packet.sl):
            return self._sl
        # A multi-rung return may fit between the requested and original
        # levels; retaining the field need not forfeit that safe step down.
        for level in range(self._sl, packet.sl):
            if len(packet.payload) <= self._payload_bytes(level=level):
                return level
        if packet.repeats <= 1:             # once, on the return
            self.io.log(f"P3 seq={packet.seq} keeps its {len(packet.payload)} B "
                        f"at SL{packet.sl}: SL{self._sl}'s field would re-cut it "
                        f"under the same counter; SL{self._sl} starts with the next")
        return packet.sl

    @property
    def _p3_data_inflight(self) -> bool:
        packet = self._inflight
        return (getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                and self.state == State.CONNECTED and self.role == ISS
                and not self.entry_pending
                and not self.io.uninvited_entry
                and packet is not None and not packet.entry and not packet.breakin
                and not packet.status & spec.STATUS_QRT)

    # -- changeover -------------------------------------------------------
    def qrt_peer_acked(self, sl: int, payload: bytes, status: int) -> bool:
        return self._qrt_peer_acked == (sl, status, payload)

    @property
    def unconfirmed_breakin(self) -> bool:
        """An emitted local turn packet still awaits peer acknowledgement."""
        return (self.state in (State.CONNECTED, State.DISCONNECTING)
                and self.role == ISS and not self.entry_pending
                and self._inflight is not None and self._inflight.breakin)

    def note_peer_raster_burst(self) -> None:
        """The driver heard a burst on the peer's corroborated raster.

        Not a decode and not attributed by a reader: `onair._MasterGrid.
        note_peer_bursts` accepts an onset only inside `MAX_PULL_S` of the comb
        three CRC frames established, which is the same evidence
        `p3_control_refusal` reads as "the peer is still transmitting". Held for
        one cycle, and spent where a CRC frame is spent -- see `_on_nak`.
        """
        self._peer_raster_burst = True

    @_owner_operation
    def on_unconfirmed_breakin_head(self) -> None:
        """Hold bytes and clock for the P3 body; the slot keys our changeover again."""
        if self.unconfirmed_breakin:
            self._rx_this_cycle = True
            self._turn_head_wait = True

    def _resume_peer_stint(self, why: str = "peer repeated its previous turn") -> None:
        """The driver proved the peer repeated its old CS3 on its old raster.

        WS8EOC 2026-09-12 13:37 repeated RMS within 1.8 ms of that raster
        after our local CS3. This is not acknowledgement of our three bytes
        or a new receive stint: retain its counter and streaming decoder.
        """
        self._empty_turn_active = None
        self.requeue_inflight()
        self._p3_non_qrt_seq = None
        if self._p3_irs_suspended is not None:
            (self._p3_irs, self._p3_rx_errors, self._p3_rx_sl,
             self._p3_climb_from, self._p3_climb_tried,
             self._p3_unread_down_sent) = self._p3_irs_suspended
            self._p3_irs_suspended = None
        self.role = IRS
        self._peer_asked_for_channel = False
        self._peer_wants_us_sending = False
        self._p3_data_turn_grant = False
        self._p3_empty_turn_grant = None
        self._gap_requested = None
        self._over_pending = self._breakin_armed = self._stint_tail = False
        self._cycle_request = None
        self._cycle_command_emitted = False
        self._clean_run = self._peer_receiving = 0
        self._turn_ack_owed = True
        self._breakin_pending = bool(self._outbuf) or self._qrt_pending
        self.io.log(f"{why} -> IRS; bytes unacknowledged, ACK first")

    def _unread_turn_spent(self, packet: _Packet) -> bool:
        """Our changeover has gone unanswered `p3_breakin_tries` times running.

        Not while the peer's own packets carry the changeover bit: that peer is
        asking us to send, and handing it the turn refuses what it asked for.
        WS8EOC 0919 22:27 sent 0x40 behind our third changeover and ACKed the
        fourth.
        """
        tries = self.cfg.p3_breakin_tries
        return (bool(tries) and packet.breakin and packet.unanswered >= tries
                and not self._peer_wants_us_sending
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3
                and self.unconfirmed_breakin and not self._qrt_pending
                and not packet.status & spec.STATUS_QRT)

    def _resume_unread_turn(self, tries: int) -> None:
        """Hand the turn back to the peer that never read our changeover.

        Nothing answered `tries` changeovers, and a peer that read one answers
        it. The peer is still the ISS on its own raster, so this end goes back
        to being its IRS, ACKs what it is sending, and breaks in again behind a
        packet that re-measures the reply position. The slot still keys: the
        ACK of the last packet we accepted, which is what a peer repeating it
        is waiting for (design U4 rule 2).

        WS8EOC 2026-11-14 01:58Z keyed fifteen changeovers into a gateway that
        read none of them, K4MSU 02:01Z about forty-five, WS8EOC 02:24Z
        twenty-seven, and none of the three ever handed the turn back. Of 89
        changeovers answered on 11-06 to 11-09, 81 were answered within three
        keyings.
        """
        self.io.log(f"changeover unanswered after {tries} keyings -> resume "
                    f"the peer's turn as IRS; the break-in waits for a fresh "
                    f"packet")
        # A repeat request to the changeover is taken as the peer holding the
        # receiving role, so after one the hand-back's premise is refuted and
        # the silence behind it is the link going, not the peer's own stint.
        # A peer read repeating its old counter after an earlier hand-back
        # refutes it too: it kept the sending role and ignored us. A first
        # REQ-less hand-back proves neither, and its peer may be ceding in
        # packets we cannot read (0913-2143, `test_b2f_loopback_ws8eoc`).
        requested = self._inflight is not None and self._inflight.repeats > 0
        ignored = self.cfg.p3_resumed_silence == "unread" and self._handbacks > 1
        changeover = self._inflight
        self._resume_peer_stint("no answer read to our changeover")
        self._resumed_unread = requested or ignored
        self._handback_changeover = (
            None if requested or ignored or self.cfg.p3_handback_silence == "lifetime"
            else changeover)
        self._handback_quiet = 0
        self._silent_cycles = 0
        self._turn_ack_pending = False      # this ACK is not the turn's: still owed
        emitted = self.io.send_cs(CS_ACK)
        if emitted != REFUSED and not getattr(self.io, "defer_rx_close",
                                              lambda: False)():
            self.on_cs_emitted(CS_ACK)

    def _resume_own_turn(self) -> None:
        """Take the unread changeover as read and send our next packet.

        A stock IRS that read the changeover answers it and then waits for
        our counter 1, keying only control words, which a receive window
        looking for the peer's packets does not count. The hand-back put the
        changeover's bytes and counter back in the queue, so they come out
        again here as the packet that was acknowledged.
        """
        packet, self._handback_changeover = self._handback_changeover, None
        self.io.log(f"nothing read for {self._handback_quiet} cycles behind our "
                    f"unread changeover -> taking it as read; ISS, next packet")
        self._handback_quiet = 0
        del self._outbuf[:len(packet.payload)]
        self._next_seq += 1
        self._take_link()
        self._turn_ack_owed = self._turn_ack_pending = False
        self._silent_cycles = 0
        self._inflight = packet
        if packet.empty_turn_recovery:
            # The unread fallback saved this very opening. Resuming it must
            # retain the empty opening and persistent bit-6 return handshake.
            self._empty_turn_active = 'opening'
        self._on_ack()
        if self._inflight is None and self.role == ISS and self.state == State.CONNECTED:
            self._start_next_packet()

    @property
    def _reclaiming(self) -> bool:
        """The strand this station is entitled to end by taking the link back.

        DERIVED, not pended. A reclaim that set `_breakin_pending` would leave a
        flag standing after a CS3 withdrew the finding, and `on_rx_packet` arms
        any pending break-in behind the next packet that decodes -- so a strand
        that resolved itself would still have cost a changeover. This condition
        is exactly as true as the evidence under it.
        """
        return self.role == IRS and self._peer_receiving >= RECLAIM_CODEWORDS

    @property
    def taking_link(self) -> bool:
        """This station's standing intent to seize the channel, either reason.

        THE STANDING INTENT, NOT THE ARMING. What licenses the packet is a
        decode inside the window that has to close early enough to reach the
        instant it keys at, so the driver asks this BEFORE the window and errs
        towards a window that closes early rather than a key it cannot make --
        `ptc.PtcHost.breakin_due` is the one caller and `onair.RadioTx.breakin_due`
        is what it feeds. Public because it was `_breakin_pending or
        _reclaiming` read through two underscores from another module.

        AND IT STANDS FOR THE WHOLE OF THE CHANGEOVER, NOT ITS FIRST CYCLE.
        `_take_link` clears `_breakin_pending` and turns us into the ISS the
        moment the packet is built, so from the second keying on this read False
        while a changeover packet was still the burst in hand -- eight of the
        nine on each of 2026-09-04's mail arms. The driver then sized the whole
        cycle for a boundary key, leaving `settle - early` for the render where a
        boundary keying gets the settle whole, and the placement it made was
        unreachable by construction. The inflight says which burst it is.
        """
        return not self._turn_ack_owed and (self._breakin_pending or self._reclaiming
                or (self._inflight is not None and self._inflight.breakin))

    def _take_link(self) -> None:
        """Become the ISS. We transmit from the next cycle, not from here.

        And the peer is still the ISS for one more cycle, because that is how
        long it takes our changeover packet to tell it otherwise -- so the
        receive stream stays open behind us (`_stint_tail`, read in
        `on_rx_packet`) rather than closing with the role.
        """
        # A peer packet from the previous turn cannot justify yielding this one.
        self._qrt_turn_wait = 0
        self._peer_asked_for_channel = False
        self._breakin_pending = self._breakin_armed = self._breakin_invited = False
        self._p3_changeover_id = None
        # WHY: P3-GEAR-1217 section 4 / CTR audit #16: an unconfirmed
        # local turn is not a fresh peer receive epoch that forgives failures.
        self._p3_irs_suspended = (self._p3_irs, self._p3_rx_errors, self._p3_rx_sl,
            self._p3_climb_from, self._p3_climb_tried, self._p3_unread_down_sent)
        self._p3_irs = _P3IrsAdaptation(qualified_level=self._p3_irs.qualified_level)
        self._over_offered = self._idle_trial_spent = False
        self._reset_p3_trial()
        self._p3_unsettled = None
        self._peer_receiving = 0
        self._stint_tail = True
        self._p3_tx_gear_command = None
        self._p3_tx_phase = 0
        self._p3_ack_next = None
        self._p3_ack_after_cs6 = False
        self._p3_cs5_count = 0
        self._p3_rx_errors, self._p3_rx_sl = 0, None
        self._p3_climb_from = None
        self._p3_climb_tried = False
        self._p3_unread_started = 0
        self._p3_unread_down_sent = False
        # An unread changeover resumes this peer stint; only a new one resets backoff.
        if not self._p3_cs4_failures:
            self._p3_cs4_backoff_sl = None
        if getattr(self.io, "protocol", self._ladder.protocol) == spec.Protocol.PACTOR3:
            # Start each transmit turn at the floor. The previous turn's speed
            # is stale; the new IRS can request a fresh climb with CS4.
            self._sl = self.cfg.min_sl
            self._established_sl = self._peer_sl = self._sl
            self.io.log(f"P3 transmit turn starts at SL{self._sl}; awaiting peer CS4")
        self.role = ISS
        self._gap_requested = None
        self._cycle_request = None
        self._cycle_command_emitted = False
        self._clean_run = 0
        # The packet this cycle carried is answered by our CS3; read as the
        # ISS's answered cycle, it kept the next one from keying at all.
        self._rx_this_cycle = False
        self.io.log("changeover -> ISS")

    def _give_link(self) -> None:
        """Become the IRS: our changeover request was acknowledged."""
        self._empty_turn_active = None
        self._peer_asked_for_channel = False
        self._peer_wants_us_sending = False
        self._p3_data_turn_grant = False
        self._p3_empty_turn_grant = None
        self._settle_p3_unsettled()
        self._over_pending = self._over_offered = False
        self._p3_non_qrt_seq = None
        self._p3_changeover_id = None
        self._reset_p3_trial()
        self._dark_windows = 0
        self._p3_tx_gear_command = None
        protocol = getattr(self.io, "protocol", self._ladder.protocol)
        if protocol == spec.Protocol.PACTOR3:
            # Every turn opens SL1 short. Carried over, the long cycle kept the
            # grid three slots wide under VE3KPG's short 0x41 packets for two
            # cycles after its CS3 (0924-0033 holds 38-39), so the first
            # changeover we owed it had no reply pair to stand on.
            self._cycle_long = False
            self._subtick = 0
            if self._qrt_keyed is not None or (self._goodbye_over is not None and not self._outbuf):
                # ACK the peer's turn once, whether CS3 answered the idle
                # or the QRT. Our changeover keys before _take_link resets
                # the sender, so start counter zero on a fresh phase here.
                self._turn_ack_owed = True
                self._p3_tx_phase = 0
                self._p3_ack_next = None
        self._goodbye_over = None       # the idle belongs to the turn just ended
        self.role = IRS
        self._gap_requested = None
        self._cycle_request = None
        self._cycle_command_emitted = False
        self._cs6_wait = 0
        # Only a driver-owned receive window establishes a new answer slot;
        # direct cycle callers still have to close the emitted packet's cycle.
        if self._receive_opportunity is not None:
            self._rx_this_cycle = False
        self._clean_run = self._peer_receiving = 0
        self._stint_tail = False
        self._reset_rx_seq()
        reset = getattr(self.io, "reset_p1_send_turn", None)
        if reset is not None:
            reset()
        self.io.log("changeover -> IRS")
        if protocol in (spec.Protocol.PACTOR1, spec.Protocol.PACTOR2):
            # CS3 cannot carry QRT. Allow the new ISS its first packet
            # and retries, even when D arrives just after the yield.
            self._qrt_turn_acked = None
            self._qrt_turn_wait = 0 if self._qrt_reclaim else QRT_TURN_TICKS
        if self._qrt_pending:
            self._breakin_pending = True     # we still owe a QRT packet
            if protocol in (spec.Protocol.PACTOR1, spec.Protocol.PACTOR2):
                self.goodbye_breaks_in = True

    def _reset_rx_seq(self) -> None:
        self._reset_p3_irs(keep_quality=True)
        self._p3_rx_errors, self._p3_rx_sl = 0, None
        self._p3_climb_from = None
        self._p3_climb_tried = False
        self._p3_unread_started = 0
        self._p3_unread_down_sent = False
        self._p3_cs4_backoff_sl, self._p3_cs4_failures = None, 0
        self._repeat_answer, self._repeat_run = None, 0
        self._repeat_pending = None
        # The peer's counter resets to 0 as it takes the link, so the expectation
        # this end grades against resets with it -- a packet one short of a stale
        # expectation reads as a repeat, and a repeat is acknowledged with its
        # payload thrown away. It has to happen on EVERY path that hands the link
        # over, which is why it lives here and not beside the calls: a connect
        # answered by a break-in -- a Winlink RMS taking the channel to send its
        # greeting -- is one of them.
        #
        # Both halves clear together. Until something has been delivered under the
        # new numbering there is nothing for a repeat to be a repeat OF, so the
        # first packet of the new direction is taken at whatever counter it
        # carries; demanding a particular one is a guess, and a wrong guess costs
        # the payload rather than a cycle. `_is_replay` is what the bytes say
        # where the counter has nothing left to say, and `_last_rx_field`
        # deliberately does NOT clear here -- it is the whole of the identity
        # that survives a reversal. Nor does `_rx_ahead`: the peer's character
        # stream runs on across its stints, so characters the host already has
        # are still owed when it takes the link back. K4MSU 2026-11-07 15:17Z
        # re-cut its SID field 111 -> 36, we broke in 39 characters ahead, and
        # clearing the distance here handed `FWIHJM$]` to the mail layer twice.
        #
        # SO THE SEED IS NOT AN EXPECTATION, it is the codeword owed while the
        # new numbering is still empty, read back through `rx_seq`. Zero reads
        # back as counter 3 and keys CS2, and CS2 is what an IRS waiting for the
        # changeover packet owes AT EVERY LEVEL: the packet it is waiting for
        # carries counter 0, so CS1 is that packet's acknowledgement, and a
        # station that has not read it must not key the word that confirms it.
        # A symmetric peer grades our codeword against the counter it has on the
        # air (`ptc._counter_logical_cs`): CS1 in that slot releases the
        # changeover packet's field -- a Winlink greeting -- and the peer never
        # sends it again. CS1 arrives on the cycle one decodes and not before,
        # because `_accept_field` has advanced the counter by then.
        self._expected_seq = 0
        self.p1_receive = ReceiveTurn()
        self._rx_seen = False
        self._gap_requested = None
        if self._rx_lent is not None:
            # The link changing hands answers whatever the peer held, the
            # unread re-cut of a lent field too, at a boundary nobody read.
            self._rx_lent = None
            self._rx_unplaced = True

    def _is_replay(self, payload: bytes, data_type: int) -> bool:
        """Match the first nonempty field's coding mode and bytes after a reversal."""
        return bool(payload) and not self._rx_seen \
            and (data_type, bytes(payload)) == self._last_rx_field

    def requeue_unkeyed(self) -> None:
        if self._inflight is not None and self._inflight.sent_sl is None:
            self.requeue_inflight()

    def requeue_inflight(self) -> None:
        """Put the unacknowledged packet back at the head of the send queue.

        For the RECOVERY yield -- the end that gave up on a silent peer -- and
        for the goodbye that has to displace an idle packet (`on_host_disconnect`).
        The information was never confirmed, so it goes out again when we next
        hold the link. A genuine new peer CS3 must NOT come here: the CS3 is
        the acknowledgement of the packet in flight, and requeueing it re-sent
        delivered bytes under a counter the break-in had reset, past a
        duplicate check that is seq-keyed -- see `_yield_link`. A driver-proven
        repeat of the previous peer turn is different: `_resume_peer_stint`
        restores those unacknowledged bytes without resetting receive numbering.

        THE COUNTER COMES BACK WITH THE PAYLOAD. It did not, for the grant: the
        packet that replaced this one was the entry packet and the numbering
        carried on so the announcement rode the field behind it. A grant settles
        its packet now (`on_rx_grant`) and no caller is left that wants the
        bytes back under a number they have never been keyed under.

        What remains here is the ARQ residue no protocol removes: if the peer
        delivered this packet and then every acknowledgement faded for the whole
        retry budget, the requeue re-sends delivered bytes under a fresh
        counter. That needs max_retries consecutive one-way losses on a link
        that still works in the other direction; the CS3 case needed one.

        `rechunk_inflight` is the other reason to unbuild a packet, and the two
        are not the same decision.
        """
        if self._inflight is None:
            return
        if self._inflight.cs6_tail_from is not None:
            self.io.log(f"P3 CS6 tail seq={self._inflight.seq}: "
                        "cannot requeue an unconfirmed counter; waiting for peer turn")
            return
        self._outbuf[:0] = self._inflight.payload
        self._next_seq -= 1
        self._inflight = None

    def rechunk_inflight(self, *, drop_breakin_head: bool = False) -> None:
        """The field under the packet in flight changed size: build it again.

        A PACTOR-1 speed-down carries the SAME information at the new field size,
        20 bytes becoming three 8-byte packets, and a protocol fallback does the
        same from 59; nothing else in the FSM can split a packet already built.
        The sequence number comes back with the payload, so a peer that DID
        decode the original catches the repeat on its duplicate check.

        AN EMPTY FIELD STAYS IN FLIGHT. Re-chunking nothing is nothing, and the
        counter is then the whole difficulty: wound back and refilled from the
        buffer, it hands a number the peer may already have acknowledged to
        DIFFERENT information, which the peer's duplicate check throws away --
        measured, a payload lost on the cycle a link fell back out of PACTOR-3
        after an idle packet. Advancing past it instead presents the peer with a
        sequence GAP, which it can only answer with a NAK it will never be
        satisfied on. Leaving it alone retransmits the same empty packet under
        the same counter, rendered in whatever protocol the link is now in, which
        is exactly what a repeat means and fits any field there is.
        """
        packet = self._inflight
        if packet is None:
            return
        if drop_breakin_head:
            # CS4 has already answered the changeover head at 200 Bd.
            packet.breakin = False
        if not packet.payload:
            return
        if packet.breakin:
            # A changeover packet stays one: it is the only packet a peer
            # waiting for our turn reads as the turn, so its field is cut to
            # the new size under the same counter and the rest goes back.
            keep = self._payload_bytes(breakin=True)
            self._outbuf[:0] = packet.payload[keep:]
            packet.payload = packet.payload[:keep]
            return
        self.requeue_inflight()

    def drop_queued_prefix(self, blob: bytes) -> bool:
        """Take unsent link-setup bytes back off the FRONT of the queue.

        The one thing that may be unqueued, and it is unqueued because nothing
        wants it any more rather than because it failed. The PACTOR-1 callsign
        announcement is queued by the spec (`ptc._answer_link_setup`) -- correct
        while the link is still setting up, and stale the moment an application
        has an answer behind it: the changeover packet's
        field is three bytes, so those three bytes are the whole of what a peer
        waiting for a login gets, and `1w9` is not a login. MEASURED, 0913-2143:
        eight changeover packets carrying `b'1w9'`, the B2F login behind them in
        `_outbuf`, and not one login byte on the air in the whole stint.

        Only from the front, only if it is still there whole, and never out of
        the packet in flight -- bytes that have been offered to the peer are the
        ARQ's, and taking them back mid-flight is how a counter and a field stop
        agreeing. `blob` is what the host wrote, escaped here the way
        `on_host_data` escaped it. Reports whether it dropped anything.
        """
        wire = compress.transparent(blob)
        if not wire or not self._outbuf.startswith(wire):
            return False
        del self._outbuf[:len(wire)]
        offered = len(self._inflight.payload) if self._inflight else 0
        offered += len(self._p4_lent)
        self.payload_ledger.discard(offered, offered + len(wire))
        self.tx_retired_setup_bytes += len(wire)
        self._buffer_raw = max(0, self._buffer_raw - len(wire))
        self.io.buffer(self._buffer_raw)
        return True

    def _closing_across_changeover(self) -> bool:
        protocol = getattr(self.io, "protocol", self._ladder.protocol)
        return self._qrt_pending and (
            protocol == spec.Protocol.PACTOR2
            or protocol == spec.Protocol.PACTOR3 and self.connect_variant == 'robust')

    def _yield_link(self, *, acked: bool = False) -> None:
        """Give way to the peer's break-in.

        `acked` is for the yields a decoded CS3 triggers, and it is the
        duplicate-suppression half of the changeover: "the IRS sends it after a
        correctly received packet", so the CS3 arrives in the acknowledgement
        slot of whatever we had in flight and IS its acknowledgement. Requeueing
        that packet re-sent bytes the peer had already delivered, under a
        counter the break-in had just reset -- five duplicate bytes into the
        payload stream, caught by this module's own loopback. The
        retry-exhaustion yield stays a requeue: there the peer has answered
        nothing, and unconfirmed information belongs in the buffer.
        """
        if self._tail_released:
            # The released tail and anything written behind it end the turn
            # as an unresolved tail does: retained, uncredited, not replayed.
            self._tail_released = False
            self.retain_unconfirmed('P3 CS6 tail retained across peer changeover')
            self.payload_ledger.hold()
            self._outbuf.clear()
            self._inflight = None
            self._buffer_raw = 0
            self.io.buffer(0)
        elif (self._inflight is not None
                and self._inflight.cs6_tail_from is not None
                and self._inflight.cs6_tail_bytes != len(self._inflight.payload)):
            # CS3 ends our turn, but cannot say whether the IRS delivered the
            # original long field or its short prefix. Preserve both the field
            # and any queued suffix, with no credit and no replay on new counters.
            # The incoming turn may carry FF; its FQ must have its own ledger.
            self.retain_unconfirmed('P3 CS6 tail retained across peer changeover')
            self.payload_ledger.hold()
            self._outbuf.clear()
            self._inflight = None
            self._buffer_raw = 0
            self.io.buffer(0)
        elif acked and (getattr(self.io, "protocol", None) != spec.Protocol.PACTOR1
                        or self._inflight is not None and self._inflight.sent_sl is not None):
            self._settle_inflight()
        else:
            self.requeue_inflight()
        # Yielding changes the role, not the lifetime of the link. A pending
        # goodbye survives in _qrt_pending and _give_link re-arms its packet;
        # exposing CONNECTED here resurrected the host state during teardown.
        self._give_link()
        if acked and not self.goodbye_breaks_in and self._closing_across_changeover():
            # A second CS3 in place of this ACK leaves both senders
            # repeating their changeovers. Take the next packet's slot.
            self._turn_ack_owed = True
            self.goodbye_breaks_in = self._ladder is P2_LADDER

    def _settle_inflight(self) -> None:
        """The packet in flight was delivered: account for it and let it go.

        `_on_ack` without the consequences -- no upgrade offer, no next packet,
        no QRT handling. A station mid-yield is not starting anything; the flags
        that survive (`_qrt_pending`, `_over_pending`) are re-examined from the
        IRS side by `_give_link`.
        """
        if self._hold_partial_cs6_tail():
            return
        self._settle_p3_unsettled()
        if self._inflight is None:
            return
        self._note_p3_taken()
        self.tx_acked_bytes += len(self._inflight.payload)
        self._buffer_raw = max(0, self._buffer_raw - len(self._inflight.payload))
        self.io.wire_confirmed(len(self._inflight.payload))
        self.io.payload_confirmed(self.payload_ledger.settle(len(self._inflight.payload)))
        self.io.buffer(self._buffer_raw)
        self._inflight = None

    # -- lifecycle --------------------------------------------------------
    def _enter_connected(self) -> None:
        self._p1_silent_cycles = 0
        self._p1_decoded_cycle = False
        self._open_link()
        self._declare_connected()

    def _open_link(self) -> None:
        """Start a link's state afresh, without yet calling it CONNECTED."""
        self.close_watch = None
        self._reset_empty_turn_recovery()
        self._recording_reason = 'disconnect'
        self._host_air_errors = 0
        self.payload_ledger = PayloadLedger()
        self._link_generation += 1
        self._p3_tx_epoch += 1
        self._p3_changeover_id = None
        self._p3_app_failed = False
        self.tx_queued_bytes = self.tx_acked_bytes = self.tx_retired_setup_bytes = 0
        self._mail_cs4_candidate = None
        self._mail_cs4_wait = None
        self._p3_unsettled = None
        self.transfer_unconfirmed = None
        self._entry_p1_current = self._p3_entry_confirmed = False
        self._entry_p1_close = False
        self._entry_local_close = False
        self._entry_quiet_cycles = self._entry_undecoded = 0
        self._entry_activity = self._entry_window_observed = False
        self._entry_p1_word, self._entry_p1_words = False, 0
        self._p3_tx_gear_command = None
        self._dark_windows = 0
        self._p3_crc_wait_ticks = 0
        self._reset_p3_irs()
        self._p3_rx_errors, self._p3_rx_sl = 0, None
        self._p3_climb_from = None
        self._p3_climb_tried = False
        self._p3_unread_started = 0
        self._p3_unread_down_sent = False
        self._p3_cs4_backoff_sl, self._p3_cs4_failures = None, 0
        self._terminal_confirm_pending = self._terminal_confirm_emitted = False
        self._terminal_confirm_ticks = 0
        self._terminal_confirm_seq = self._terminal_header = 1
        self._turn_ack_owed = self._turn_ack_pending = False
        self._turn_head_wait = self._turn_ack_cycle = False
        self._qrt_keyed = None
        self._p3_non_qrt_seq = None
        self._qrt_peer_packet = self._qrt_peer_acked = None
        self.said_goodbye = self.goodbye_acked = self.peer_closed = self.goodbye_breaks_in = False
        self.terminal_confirm_started = False
        self._goodbye_cycles = self._goodbye_subtick = 0
        self._peer_packet_cycle = self._rx_held = False
        self._disconnect_ticks = None
        self.goodbye_unplaceable = False
        self._budget_goodbye = False
        self._rx_close_pending = False
        self._rx_close_cycles = self._rx_close_subtick = 0
        self._sl = self.cfg.min_sl
        self._established_sl = self._peer_sl = self._sl
        self._clean_run = 0
        self._repeat_answer = None
        self._reset_p3_trial()
        self._repeat_run = 0
        self._repeat_pending = None
        self._cycle_long = False
        self._cycle_request = None
        self._cycle_command_emitted = False
        self._cs6_wait = 0
        self._subtick = 0
        # A burst heard while CALLING is not a burst heard on the link, and the
        # connect budget is the only thing entitled to spend it. Left standing,
        # rig-session-20260814-212300's single `peer burst heard (not decoded)`
        # of cycle 6 was still true nine silent hold cycles later and would have
        # bought the yield in `_on_nak` by itself.
        self._peer_heard = self._peer_asked_for_channel = False
        self.peer_reads = 0
        self._peer_wants_us_sending = self._peer_frame_cycle = False
        self._p3_data_turn_grant = False
        self._p3_empty_turn_grant = None
        self._peer_raster_burst = False
        self._peer_receiving = 0
        self._stint_tail = False
        self._burst_at_anchor = False
        # Counting from ONE. "Das erste normale Datenpaket mit Head=AA (HEX) und
        # Paketzaehler=1" -- the connect burst is packet zero (its own header is
        # the 0x55 sync byte) and the first data packet is one. Starting at zero
        # and patching it up at the PACTOR-1 seam, which is what `(status & 3) or
        # 1` in ptc.send_packet did, gave the first TWO packets of every link the
        # same counter, so the far end's duplicate check had to throw one away.
        self._next_seq = self._expected_seq = 1
        self._p3_tx_phase = 0
        self._p3_ack_next = None
        self._p3_ack_after_cs6 = False
        self._p3_cs5_count = 0
        self.p1_receive = ReceiveTurn(initial_reply=pactor1.CS_ACK_A)
        self._rx_seen = False
        self._gap_requested = None
        self._rx_ahead = 0
        self._rx_lent, self._rx_unplaced = None, False
        self._last_rx_field = self._last_p1_rx_chars = None
        self._last_rx_chars = self._last_rx_decoder = None
        self._rx_decoder = compress.Decoder()      # a new link is a new stream
        self._rx_si = compress.Supervisor()
        self.acked = 0

    def _declare_connected(self) -> None:
        self._to(State.CONNECTED)
        self.announce_link()

    def announce_link(self) -> None:
        inherit_boundaries(self, self.io)
        contact_established(self, 'pactor', self.mycall, self.dxcall)
        self.io.connected(self.mycall, self.dxcall)

    @property
    def p1_link_lost(self) -> bool:
        return self._p1_silent_cycles >= P1_LINK_TIMEOUT_CYCLES

    def note_missed_slot(self) -> None:
        """An owned answer was withheld; the contact continues on stock loss accounting."""
        self.missed_slots += 1
        # The receive operation already attempted this owned answer. Keep its
        # cycle receipt so on_cycle cannot try a second key in the same slot.
        self._charge_host_air_error()

    def note_p1_decoded(self) -> None:
        # Standing rule / stock reference facts (12-12) §7: decoded peer words,
        # including grants, interrupt MAXErr independently of their meaning.
        self._p1_decoded_cycle = True
        self._p1_silent_cycles = 0

    def _give_up(self, why: str) -> None:
        """End a live link by saying so, rather than by ceasing to transmit.

        Every budget in this module used to reach `on_host_abort`, which is the
        HOST's "stop now" -- right for a host that has stopped caring and wrong
        for a station that has. It tears the FSM down without putting anything on
        the air, and the peer goes on owing its side of a cycle to somebody who
        left; the protocol gives it no inactivity timeout to notice with, so it
        holds the channel until an operator ends it (`GOODBYE_CYCLES`).

        MEASURED, four sessions on 2026-08-22 (act-01, act-04, act-06, act-07):
        the upgrade went unanswered, the link fell back to PACTOR-1, the retry
        budget yielded the channel to a peer that had never asked for it, and
        this end then vanished from the IRS role -- both stations holding the
        receiving role, which sounds on the rig like both stations waiting to
        receive.

        `on_host_disconnect` is the whole of the goodbye and knows both roles: an
        IRS breaks in to send one, because QRT rides a packet. What is left here
        is the discard that lets that packet be built -- the buffer and the
        packet in flight were never confirmed and there is no cycle left to
        confirm them in -- and the idempotence, so that a budget running out
        again during the teardown does not start a second goodbye. What ends the
        first one is `GOODBYE_CYCLES`, in `on_cycle`.
        """
        # Standing rule "never fix a stall by disconnecting";
        # stock reference facts (12-12) §7: local seams and repeats are not MAXErr.
        if (getattr(self.io, 'protocol', None) == spec.Protocol.PACTOR1
                and self.state == State.CONNECTED and not self._qrt_pending
                and not self.p1_link_lost):
            return
        if self.answering_grant:
            self.io.log(f"{why}; granted P3 entry continues until peer quiet or operator close")
            return
        self._recording_reason = why
        self._peer_wants_us_sending = False
        self._p3_data_turn_grant = False
        self._p3_empty_turn_grant = None
        cs6_unsettled = (self._p3_unsettled is not None
                         and self._p3_unsettled.unsettled_by == CS_CYCLE_TOG)
        if (cs6_unsettled
                or ((self.unconfirmed_breakin or self._p3_data_inflight)
                    and (self.transfer_unconfirmed is None or self.payload_ledger.held))):
            self.retain_unconfirmed(why)
        if cs6_unsettled:
            self._p3_unsettled = None
        if self._qrt_pending:
            ending = ("the goodbye went unanswered" if self.said_goodbye
                      else "goodbye could not be placed")
            self.goodbye_unplaceable = not self.said_goodbye
            self.io.log(f"{why} -> abort, {ending}")
            self.on_host_abort()
            return
        self.io.log(f"{why} -> QRT")
        self.drop_waiting()
        if ((self.entry_pending or self.io.uninvited_entry)
                and getattr(self.io, 'no_p3_fallback', False)):
            prepare = getattr(self.io, 'prepare_p1_entry_goodbye', None)
            if prepare is None or not prepare():
                self.retain_unconfirmed(why)
                self.io.log('unconfirmed P3 entry; no current P1 close evidence -> closed locally')
                self.on_host_abort()
                return
        self._outbuf.clear()
        self._budget_goodbye = (
            getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3)
        packet = self._inflight
        if self._budget_goodbye and self.role == ISS and packet is not None:
            self._reuse_p3_counter(packet)
        else:
            self._inflight = None
        self.on_host_disconnect(local=False)

    def _reuse_p3_counter(self, packet: _Packet) -> None:
        # A refused descent can leave the planned phase ahead of the keyed copy.
        self._next_seq -= 1
        if packet.p3_request is not None:
            self._p3_tx_phase = (packet.seq & 1) ^ packet.p3_request
            self._p3_ack_next = packet.p3_ack
        self._p3_ack_after_cs6 = False
        self._inflight = None

    def retain_unconfirmed(self, reason: str | None = None) -> None:
        """Retain modem-owned wire bytes without crediting delivery."""
        held = self._p3_unsettled
        packet = held or self._inflight
        suffix = bytes(self._outbuf)
        if held is not None and self._inflight is not None:
            suffix = self._inflight.payload + suffix
        if self.payload_ledger.held and self.transfer_unconfirmed is not None:
            # A later turn also ended unconfirmed. Keep the first ambiguous
            # field and append this turn once; moving its ledger prevents a
            # later finalizer from appending or settling those bytes again.
            self.transfer_unconfirmed['suffix'] += (packet.payload if packet else b'') + suffix
            self.payload_ledger.hold()
            if reason is not None:
                self.transfer_unconfirmed['reason'] = reason
            return
        self.transfer_unconfirmed = dict(
            counter=packet.seq if packet else None,
            status=packet.status if packet else None,
            sl=(packet.cs6_tail_from or packet.sl) if packet else None,
            field=packet.payload if packet else b'', suffix=suffix)
        if reason is not None:
            self.transfer_unconfirmed['reason'] = reason
        self.unconfirmed_transfers.append(self.transfer_unconfirmed)

    def confirm_retained(self) -> None:
        """Credit a retained field that the far end's application has answered.

        CS3 cannot say which copy of a re-cut tail the peer kept, but a reply
        to the whole message can. A suffix may never have been keyed, so a
        record that holds one stands.
        """
        retained = self.transfer_unconfirmed
        if retained is None or not self.payload_ledger.held or retained['suffix']:
            return
        self.transfer_unconfirmed = None
        self.unconfirmed_transfers = [
            record for record in self.unconfirmed_transfers if record is not retained]
        size = len(retained['field'])
        self.tx_acked_bytes += size
        self.io.log(f"the peer's reply confirms the {size}B retained field")
        self.io.wire_confirmed(size)
        self.io.payload_confirmed(self.payload_ledger.settle_held())

    def _mail_cs4_resend(self) -> None:
        """Key the retained field again, exactly: same bytes, counter and level.

        The peer's reply is read only in the interval after a packet we
        physically keyed, so a wait that stops keying can never hear the
        CS1/CS2 it waits for (K4MSU 2026-11-06 04:58: 37 silent cycles while
        the gateway answered). A repeated CS4 still credits nothing and cannot
        restart the bounded wait; an exact repeat cannot duplicate bytes,
        because the counter is unchanged.
        """
        packet = self._inflight
        if (self._mail_cs4_ceded or packet is None
                or self._mail_cs4_wait + 1 >= self.cfg.p3_mail_cs4_wait_ticks):
            return
        if (packet.sent_at_level > 0 and not packet.breakin
                and getattr(self.io, "protocol", None) == spec.Protocol.PACTOR3):
            self.io.log(f"P3 mail CS4 confirmation: exact-field repeat "
                        f"{self._mail_cs4_wait}/{self.cfg.p3_mail_cs4_wait_ticks}, "
                        f"seq={packet.seq}, uncredited")
            self._sent(self.io.send_packet(packet.sl, packet.payload,
                                           packet.status, breakin=False))

    def _mail_cs4_yield(self, what: str) -> None:
        """End the wait because the peer took the link, and give it the link.

        CS3 is sent "after a correctly received packet", so the break-in
        settles the retained field as it settles any packet in flight
        (`_yield_link`) -- if the field was ever keyed. One the transmitter
        refused every time is still ours to send. Keeping the wait instead
        swallowed every packet of the peer's turn for its whole bound and tore
        the link down: a gateway breaking in to deliver mail after our FS cost
        the session.
        """
        packet = self._inflight
        keyed = packet.sent_at_level > 0
        self.io.log(f"P3 mail CS4 wait: the peer took the link ({what}); seq={packet.seq}, "
                    f"{len(packet.payload)}B " + ("settled by its break-in, not by CS1/CS2"
                                                  if keyed else "never keyed, requeued"))
        self._mail_cs4_wait = None
        self._mail_cs4_candidate = None
        self._yield_link(acked=keyed)

    def _end_mail_unconfirmed(self) -> None:
        packet = self._inflight
        self.retain_unconfirmed()
        self.io.log(f"transfer unconfirmed: seq={packet.seq}, "
                    f"field {len(packet.payload)}B and suffix {len(self._outbuf)}B retained")
        self._mail_cs4_wait = None
        self._finish_disconnected()

    def _finish_disconnected(self) -> None:
        if self.state in (State.DISCONNECTED, State.LISTENING):
            return
        self._cancel_p3_proposals()
        if self._mail_cs4_wait is not None:
            self._end_mail_unconfirmed()
            return
        self._mail_cs4_candidate = None
        self._mail_cs4_wait = None
        if (self.payload_ledger.pending
                and (self.transfer_unconfirmed is None
                     or self.payload_ledger.held and self.payload_ledger.wire_pending)):
            self.retain_unconfirmed("teardown with unconfirmed host payload")
        if self.transfer_unconfirmed is not None:
            self.transfer_unconfirmed.update(
                host_accepted=self.payload_ledger.accepted,
                host_confirmed=self.payload_ledger.confirmed,
                host_unconfirmed=self.payload_ledger.unconfirmed,
                contact_generation=self._link_generation)
        self.drop_waiting()
        self.payload_ledger.retire()
        # An entry the peer never read belongs to this link, not the next call.
        self.entry_pending = False
        self._entry_p1_current = False
        self._entry_close_limit = 0
        self._entry_p1_close = False
        self._entry_local_close = False
        self._p4_lent = b""
        self.withdrawing = False
        self.p4_expected = False
        self.p4_heard.clear()
        self._terminal_confirm_pending = self._terminal_confirm_emitted = False
        self._terminal_confirm_ticks = 0
        self._terminal_confirm_seq = self._terminal_header = 1
        self._repeat_answer, self._repeat_run = None, 0
        self._repeat_pending = None
        self._turn_ack_owed = self._turn_ack_pending = False
        self._turn_head_wait = self._turn_ack_cycle = False
        self._qrt_keyed = None
        self._qrt_peer_packet = self._qrt_peer_acked = None
        self._disconnect_ticks = None
        self._budget_goodbye = False
        self._cycle_request = None
        self._cycle_command_emitted = False
        self._outbuf.clear()
        self._inflight = None
        self._buffer_raw = 0
        self._tail_released = False
        self._over_pending = self._breakin_pending = self._qrt_pending = False
        self._qrt_turn_wait = 0
        self._qrt_turn_acked = None
        self._qrt_turn_head = self._qrt_reclaim = False
        self._empty_turn_pending = False
        self._empty_turn_active = None
        self._goodbye_over = None
        self._breakin_invited = self._idle_trial_spent = False
        self._reset_p3_trial()
        self.p1_receive = ReceiveTurn()
        self._rx_close_pending = False
        self._rx_close_cycles = self._rx_close_subtick = 0
        self._breakin_armed = self._stint_tail = False
        self._recovering = False
        self._peer_asked_for_channel = False
        self._peer_wants_us_sending = self._peer_frame_cycle = False
        self._p3_data_turn_grant = False
        self._p3_empty_turn_grant = None
        self._peer_raster_burst = False
        self._peer_receiving = 0
        self.caller_unread = False
        self._unanswered_upgrade = None
        self.role, self.answering = None, False
        self.connect_variant = "normal"
        self._upgrade_granted = False
        contact_ended(self, getattr(self, '_recording_reason', 'disconnect'))
        self.io.disconnected()
        self.cipher = None
        self._to(State.LISTENING if self._listen and not self._scan_hold else State.DISCONNECTED)


# --------------------------------------------------------------------------- #
# Length-prefixed reassembly (same scheme as kestrel frames.py) — deliver
# exactly the bytes the host wrote, ignoring packet zero-padding.
# --------------------------------------------------------------------------- #
# In-memory loopback self-test: two PactorArq endpoints exchange a real session.
def _selftest() -> None:
    """Both changeover directions, a pre-empted live packet, a lost break-in, a
    break-in read from its CS3 head alone and a QRT, asserting byte-exact
    delivery both ways.

    A function rather than a bare ``__main__`` block, because a self-test that
    only runs when someone types the module name is how five duplicate bytes
    rode through a green suite on 2026-08-03: pytest never collects
    ``__main__``, so the one gate that covered the requeue-across-changeover
    path never ran. `tests/shrike/test_arq.py` collects this; the module name
    still runs it directly.
    """

    class LoopIO(ArqIO):
        """Routes this endpoint's outputs into the peer's input events.

        The 'channel' is a shared event queue; a driver clocks the cycle grid.
        `drop_next` corrupts the next data packet once, `drop_cs` loses the next
        control signal, `drop_breakin` loses the next changeover packet and
        `breakin_to_cs` strips the next changeover packet down to its CS3 head,
        to exercise the NAK, the unacknowledged, the lost-turnaround and the
        head-only break-in paths.

        `on_packet` fires as this end transmits one, which is how a test arms a
        loss against a TRANSMISSION rather than against a cycle count. `pump`
        settles a whole exchange, so one keepalive can carry a station's entire
        buffer inside a single call and a drop armed between two hand-clocked
        cycles lands on whatever burst that leaves.
        """
        def __init__(self, name):
            self.name = name
            self.delivered = bytearray()
            self.q: list = []                # (kind, args) events for the peer
            self.drop_next = False
            self.drop_cs = False
            self.drop_breakin = False
            self.breakin_to_cs = False
            self.on_packet = None

        def connect_burst(self, mycall, dxcall):
            self.q.append(("connect", (mycall, dxcall)))
        def send_packet(self, sl, payload, status, breakin=False):
            ok, self.drop_next = not self.drop_next, False
            if self.drop_breakin and breakin:
                self.drop_breakin = False
                return
            if self.breakin_to_cs and breakin:
                # The body is lost to the channel; the CS3 head decodes alone,
                # so it arrives at the peer as a bare control signal.
                self.breakin_to_cs = False
                self.q.append(("cs", (CS_BREAKIN,)))
                if self.on_packet is not None:
                    self.on_packet()
                return
            # Snapshot the transmitted header's cycle, not its status request.
            self.q.append(("packet", (sl, payload, status, ok, breakin,
                                       None, self.fsm.cycle_long)))
            if self.on_packet is not None:
                self.on_packet()
        def send_cs(self, cs_index):
            if self.drop_cs:
                self.drop_cs = False
                return
            self.q.append(("cs", (cs_index,)))
        def connected(self, mycall, dxcall):
            print(f"  [{self.name}] CONNECTED {mycall} <- {dxcall}")
        def disconnected(self):
            print(f"  [{self.name}] DISCONNECTED")
        def deliver(self, blob):
            self.delivered += blob
        def buffer(self, n): pass
        def log(self, m): pass  # print(f"  [{self.name}] {m}")

    a_io, b_io = LoopIO("A"), LoopIO("B")
    A, B = PactorArq(a_io), PactorArq(b_io)
    a_io.fsm, b_io.fsm = A, B
    ends = ((A, a_io), (B, b_io))

    def pump():
        """Deliver all queued events between the two endpoints until quiescent."""
        for _ in range(200):
            moved = False
            for src, dst in ((a_io, B), (b_io, A)):
                while src.q:
                    moved = True
                    kind, args = src.q.pop(0)
                    getattr(dst, {"connect": "on_rx_connect", "packet": "on_rx_packet",
                                  "cs": "on_rx_cs"}[kind])(*args)
            if not moved:
                return
        raise RuntimeError("pump did not settle")

    def run(cycles=40, until=None):
        """Clock the cycle grid, both ends per cycle, until `until` holds."""
        for _ in range(cycles):
            for fsm, _io in ends:
                fsm.on_cycle()
                pump()
            if until is not None and until():
                return
        if until is not None:
            raise AssertionError("session did not settle")

    def idle(fsm):
        return not fsm._outbuf and fsm._inflight is None

    msg_a = b"HELLO DE SHRIKE - PACTOR-3 ARQ LOOPBACK TEST - " * 6      # ~282 bytes
    msg_b = b"; SHRIKE ECHO - THE OTHER DIRECTION - " * 5               # ~190 bytes
    msg_a2 = b"FF\r73 DE N0CALL SK\r"
    msg_b2 = b"; STRANDED-ISS RECOVERY PROBE\r"
    msg_b3 = b"73 OM"           # one packet at any speed level (5 bytes at SL1)

    B.on_host_listen(True)
    A.on_host_connect("N0CALL", "N0DX")
    pump()
    assert A.state == State.CONNECTED and B.state == State.CONNECTED, "connect failed"
    assert (A.role, B.role) == (ISS, IRS), "roles not assigned by the connect"

    # -- A -> B, with one corrupted packet to exercise the NAK path -------
    A.on_host_data(msg_a)
    a_io.drop_next = True
    run(until=lambda: idle(A))

    # -- A hands over (%O as ISS): the request rides the next status byte --
    A.on_host_over()
    run(until=lambda: A.role == IRS and B.role == ISS)
    print(f"  changeover 1: A={A.role} B={B.role}")

    # -- B -> A, in the other direction. Losing A's ACK of the first packet
    #    leaves B holding it, so the break-in below has to pre-empt a live
    #    packet -- the case that tests the requeue and the duplicate check.
    B.on_host_data(msg_b)
    # WHICH control signal is lost decides what this tests. The IRS owes the ISS
    # one every cycle whether or not it decoded anything, so a drop armed by the
    # clock is spent on A's keepalive and B's packet comes back acknowledged --
    # which is not the state the break-in below is meant to pre-empt. Arm it on
    # B's own first transmission instead, where it cannot land anywhere else.
    def lose_the_answer():
        a_io.drop_cs = True
        b_io.on_packet = None

    b_io.on_packet = lose_the_answer
    # ONE cycle: an ISS whose acknowledgement leaves it with an empty buffer still
    # transmits in the following cycle, so B's first packet goes out at once.
    run(cycles=1)
    assert B._inflight is not None, "B should be holding an unacknowledged packet"

    # -- A takes the link back by force (%I / CS3 break-in) ----------------
    A.on_host_breakin()
    run(until=lambda: A.role == ISS and B.role == IRS)
    print(f"  changeover 2: A={A.role} B={B.role} (pre-empted a live packet)")

    A.on_host_data(msg_a2)
    run(until=lambda: idle(A))

    # -- back to B so it can finish what the break-in interrupted ----------
    A.on_host_over()
    run(until=lambda: B.role == ISS and idle(B))

    # -- a lost break-in: both ends believe they are the ISS ---------------
    # Half-duplex on a cycle grid, so neither can hear the other transmitting.
    # The stalled ISS has to yield on its own to break the deafness.
    B.on_host_data(msg_b2)
    a_io.drop_breakin = True                  # A's changeover packet never lands
    A.on_host_breakin()
    # TWO cycles to the strand, not one: a break-in only goes out behind a
    # packet that decoded -- the CS3 replaces that packet's acknowledgement --
    # so A spends the first cycle reading B before it can seize the second.
    run(cycles=2)
    assert A.role == ISS and B.role == ISS, "the lost CS3 should strand both as ISS"
    run(until=lambda: (A.role, B.role) in ((ISS, IRS), (IRS, ISS)),
        cycles=4 * (A.cfg.max_retries + 2))
    print(f"  recovered from a lost break-in: A={A.role} B={B.role}")
    assert A.state == State.CONNECTED and B.state == State.CONNECTED, "link lost"
    # The probe is still queued at B, which comes out of the recovery as the IRS,
    # so the link has to be turned around once more before it can go out -- and
    # the recovery is only worth anything if the link carries traffic afterwards.
    # Without the turnaround this would also settle by the link DYING, with the
    # probe cleared out of B's buffer on the way down.
    if A.role == ISS:
        A.on_host_over()
        run(until=lambda: B.role == ISS)
    run(until=lambda: idle(A) and idle(B))

    # -- a break-in recognised from its CS3 head alone ---------------------
    # The changeover packet's body is lost to the channel; what survives is the
    # codeword in the acknowledgement slot, so the yield runs from `on_rx_cs`
    # rather than from a decoded packet -- the other place the fix in
    # `_yield_link` has to hold. The head is still the acknowledgement of the
    # packet B has in flight: B must settle it, not requeue it, or the bytes A
    # already delivered go out again once the link turns around.
    B.on_host_data(msg_b3)

    def lose_this_answer_too():
        a_io.drop_cs = True
        b_io.on_packet = None

    b_io.on_packet = lose_this_answer_too
    run(cycles=1)
    assert B._inflight is not None, "B should be holding an unacknowledged packet"
    a_io.breakin_to_cs = True         # A's changeover packet arrives head-only
    A.on_host_breakin()
    run(until=lambda: A.role == ISS and B.role == IRS)
    assert not a_io.breakin_to_cs, "the head-only break-in never went out"
    assert B._inflight is None and not B._outbuf, \
        "the CS3 head acknowledges the packet in flight: settle it, not requeue"
    print(f"  changeover 3: A={A.role} B={B.role} (break-in read from its CS3 head)")
    run(until=lambda: idle(A) and idle(B))
    # ...and hand the link back, so anything a requeue put back in B's buffer
    # would go out again and break the byte-exact accounting below.
    A.on_host_over()
    run(until=lambda: B.role == ISS and idle(B))

    # -- QRT, from the receiving end: break in first, then send it ---------
    A.on_host_disconnect()
    run(until=lambda: A.state in (State.DISCONNECTED, State.LISTENING))

    to_b, to_a = bytes(b_io.delivered), bytes(a_io.delivered)
    print(f"A->B {len(to_b)}/{len(msg_a + msg_a2)} bytes, "
          f"B->A {len(to_a)}/{len(msg_b + msg_b2 + msg_b3)} bytes")
    print(f"final states: A={A.state} B={B.state}; final SL={A._sl}")
    assert to_b == msg_a + msg_a2, "A->B payload not byte-exact"
    assert to_a == msg_b + msg_b2 + msg_b3, "B->A payload not byte-exact"
    assert A.state in (State.DISCONNECTED, State.LISTENING), "A not disconnected"
    assert B.state == State.LISTENING, "B not disconnected"
    print("ALL PASS")


if __name__ == "__main__":
    _selftest()
