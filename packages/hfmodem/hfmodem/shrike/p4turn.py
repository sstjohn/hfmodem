# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pure experimental P4 turn machine. Proposals are not emissions.

No radio, audio, wall clock or decoder lives here. Only a Keyed outcome moves
an outgoing step; a full accepted ack or associated data reply settles bytes.
"""

from hfmodem.core.recording import contact_ended

from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import count, groupby, islice
from time import monotonic
from .p4observation import (Kind, PEER_WORD_CFO_HZ, Registered, RegisteredObservation,
                            LONG_RESPONSE_LATE_S, P4Timing, WORD_HORIZON_S)
from .p4frame import Status
from .p4host import (P4LateFrame, P4StreamFailure, opened, prefix,
                     readable_source, source_payload)
from .p4credit import ReceiptContext, SourceReceipt
from . import p4words, spec

DATA_KINDS = (Kind.BODY, Kind.NORMAL, Kind.CHIRP, Kind.LONG)

CYCLE = {kind: P4Timing().period(kind) for kind in Kind}
# On air, between stock stations: an answer starts 0.921-0.930 after a short
# packet's onset and 3.42-3.43 after a long's, and a sender's own packets are
# exactly one cycle apart (k0003, S1, S2), so answer + 0.325 is the next slot.
# These are air times; the station's P4 answer residual carries its own
# latency, which is what kept a 0.910 local key from being read as early.
ANSWER_S = P4Timing().ours(Kind.SHORT)
LONG_ANSWER_S = P4Timing().ours(Kind.LONG)
T = {Kind.SHORT: ANSWER_S, Kind.BODY: ANSWER_S, Kind.NORMAL: ANSWER_S,
     Kind.LONG: LONG_ANSWER_S, Kind.CHIRP: LONG_ANSWER_S}
# A stock word to a long starts 3.420-3.431 after it and ends 76-86 ms before
# the sender's next long (k0003 1468.111, S1 99.2795, S2 85.8817).
LONG_WORD_GUARD_S = .075
# What follows a robust-short value on tape.
# Transitions are SEEN; the value as a level is INFERRED, and v13 also opens
# walks that end elsewhere.
LADDER_MEANING = {
    **dict.fromkeys((7, 38, 6, 9, 8), 'opening'),
    **dict.fromkeys((53, 55, 5), 'SL1 chirp next'),
    49: 'SL2 next',
    **dict.fromkeys((13, 60, 61), 'SL3 next'),
    **dict.fromkeys((58, 59), 'SL4 next'),
    10: 'SL5 short next',
    37: 'close',
}


def empty_turn(status, data):
    return (status.protocol == 2 and readable_source(status, data)
            and not source_payload(status, data))


def short_counter(value):
    """A robust short stands in the counter sequence like a packet, and the
    packet keyed after it carries its counter: 34 of 34 stock pairs."""
    return (2 - value) % 4


# From 48 up, value >> 2 names the form that follows: 48-51 an SL2 long, 52-55
# a chirp, 56-59 an SL4 long, 60-63 an SL3 long.
ANNOUNCED = (2, Kind.CHIRP, 4, 3)


def announcing(form, counter):
    """The short that names the long or chirp to follow at `counter`."""
    return 48 + 4 * ANNOUNCED.index(form) + (2 - counter) % 4


def announced(value):
    return ANNOUNCED[(value >> 2) - 12] if value >= 48 else None


# A turn's first short is one counter on from the body before it, v13 after
# c0; the next keeps the counter and changes form, or advances it by one.
LADDER_LONG = (13, announcing(3, 2))
LONG_LADDERS = {2: (announcing(2, 1),), 3: LADDER_LONG, 4: (8, announcing(4, 3))}
# Gateways open with v13 up to 217 bytes to send and with v61, SL3 at the
# body's next counter, from 252 (k0003 1490.237 v61, 1462.187 v13 with 123).
# The cut-off between them is inferred.
LADDER_LOADED = (announcing(3, 1),)
LOADED_BYTES = 252
LONG_BYTES = {2: 40, 3: 69, 4: 141, 5: 203, 6: 514, 7: 1031, 8: 1549, 9: 2066, 10: 2584}
SHORT_BYTES = {5: 40, 6: 84}
LADDER_CHIRP = (13, announcing(2, 1), announcing(Kind.CHIRP, 1))
# The form a stock sender falls to when one is refused or goes unanswered; None
# is the normal short. S1 93.350: normal short to SL4 through v8, v59. S2
# 82.470: SL4 long to SL3. Camp seg-0029 921.869-944.400: SL3 to SL2 to chirps.
# The rungs that announce them walk the same way: v60 to v48 (S3 4.350), v49
# to v53 (S4 88.790). Higher normal levels descend one published level;
# that extension is policy, not established stock negotiation behavior.
STEP_DOWN = {10: 9, 9: 8, 8: 7, 7: 6, 6: 5, 5: 4, None: 4, 4: 3, 3: 2, 2: Kind.CHIRP}
# T27 to a long asks for the next bytes one form up: S2 22.460, 44.960 and
# 86.210 went SF-16 to SF8. Without normal longs the ladder caps at SL4.
# Chirp -> SL2 has no tape: rule 4, WS8EOC-80 12-13 15:21Z 39.108.
STEP_UP = {Kind.CHIRP: 2, 2: 3, 3: 4, 4: 4}


def packet_below(packet):
    """(form, the form below it, the shorts that lead there) for a data packet.

    A normal short gives way through two shorts, each a counter on: a value
    from 8 to 11 one past the packet's counter, then the short announcing the
    long two past it. A refused c1 keys 8, 59 and a long c3 (S1 93.350)."""
    form = packet.level if packet.kind == Kind.LONG else None
    below = STEP_DOWN[form]
    if form is not None and form >= 6:
        return form, below, ()
    counter = packet.status & 3
    return form, below, ((8 + (1 - counter) % 4, announcing(below, (counter + 2) % 4))
                         if form is None else (announcing(below, counter),))


def recut_status(packet, payload):
    """Keep the packet's status, retiring its offer when the cut leaves bytes.

    Camp seg-0029 921.869-936.900 retains c2: 0x42 in the full 35-byte
    long becomes 0x02 in its 22-byte chirp prefix. It does not become 0x62.
    """
    status = packet.status
    if status & 0x60 == 0x40 and len(payload) < len(packet.payload):
        status &= ~0x40
    return status


def rung_below(value):
    """(form, short) keyed in place of a long's rung nobody acknowledged: the
    form below the one it announces, SL2 when it announces none, at its counter."""
    below = STEP_DOWN[announced(value)] if value >= 48 else 2
    return below, announcing(below, short_counter(value))


def idle_open(body):
    """The first short of a turn with nothing to send, one counter on from the
    body that opened it: v13 behind c0, v12 behind c1. v13 behind c1 reads as
    a lost packet."""
    return 12 + (1 - body.status) % 4


def idle_after(value, word, *, trial=False):
    """The short a sender with nothing to send keys behind `value`, None for
    the 0x40 normal that offers the turn back.

    A changed plain word goes one counter on in the same four values: v13,
    v12, v15, v14 (WS8EOC-40 12-12 14:33Z 49.1). T27 asks for more: v12-v15 to
    v8-v11, one counter on, and v8-v11 to the normal at its counter (k0003
    1483.060-1488.061: X27, T27, X27, T27). `trial` is a first v8-v11 whose
    plain word is not the one before the T27: it goes again as v12-v15 at its
    counter (VE3KPG 12-24 01:08Z v12/V27, v15/T27, v10/X27, v14). Gateways
    keyed v8-v11 behind a plain word to v12-v15 in none of 47 idle steps, and
    VE3KPG-80 12-24 06:18Z left our v11 there and the normal after it unread."""
    counter = short_counter(value)
    # S5a 12.288: W27 takes v11 and steps down to v14 at 13.538.
    if value >= 12 or word == 'W27':
        return (8 if word == 'T27' else 12) + (1 - counter) % 4
    if word == 'T27':
        return None
    return 12 + (2 - counter) % 4 if trial else 8 + (1 - counter) % 4


def idle_announce(value, word=None, kind=Kind.LONG):
    """Announce queued bytes one counter on. W27 lowers SL4 to SL3."""
    if kind == Kind.LONG:
        kind = 3 if value >= 12 or word == 'W27' else 4
    elif kind != Kind.CHIRP:
        return None
    return announcing(kind, (short_counter(value) + 1) % 4)
HANDBACK_REOFFER_SECONDS = 20.
WEAK_COHERENCE = .09
CLOSE_TIMEOUT_S = 30.
# Rows 7/34: the same word, or none, keys a long again in its form
# (18/18); only Z27 lowers it at its counter (rule 4, row 11). A long
# re-cut unasked drew Z27 to the floor (WS8EOC-40 12-19 22:39Z SL4 c3,
# VE3KPG-40 22:24Z SL6 c2). Thirty copies bound the patience; no stock
# tape gives a count.
DATA_COPIES = 30
# A held word can lower a normal after three copies. Silence cannot.
SHORT_COPIES = 3
# A late decode can owe a word or changeover reply one full peer cycle later.
REPLY_DRAIN_S = P4Timing().reply_drain()
_peer_watch_generations = count(1)


def ack_word(register, packet):
    """The word for an answer slot, from the last word we keyed.

    Nothing decoded (`packet` None) keys the register again; this ordinary
    repeat request runs every owned slot (k0078b V27 x30, k0049
    1650-1654, mon 4001-4006). An ordinary new 'taken' packet draws X27,
    or V27 when the register is X27 (S1 110.800,
    112.050; B2 28:36.567-28:39.067); 'up' and 'down' draw T27 and W27, which
    ask for the next packet one form up or down (S2 22.460, 37.460); a short
    that announces a long or chirp, 'announce', keeps U27 (VE3KPG-40
    12-12 19:39Z, K4MSU-80 12-12 12:52Z, WS8EOC-40 12-12 14:23Z:
    eight U27 answers over four repeat sequences). 'refused' draws
    Z27 and the sender cuts the same bytes in another form (S1 92.100, S2 78.712), and a
    'request' for the turn draws the V27 that grants it (k0003 1473.710).
    The up-trial after our T27 is the exception: `P4Turn._irs_trial_word`."""
    if packet is None:
        return register
    if packet == 'request':
        return 'V27'
    if packet == 'refused':
        return 'Z27'
    if packet == 'announce':
        return 'U27'
    step = {'up': 'T27', 'down': 'W27'}.get(packet)
    if step is not None and step != register:
        return step
    return 'V27' if register == 'X27' else 'X27'


def sender_reaction(heard, word, trial_success=None):
    """What a sender does with the word in its answer slot, `heard` being the
    last word it heard before.

    The same word, or none, is 'repeat': the packet goes again on the other
    header (k0003 1526.161, S2 10.282). A different word is 'advance'; T27 and
    W27 also move the next packet 'up' or 'down' a form (S2 22.460, 97.46).
    T27 alone arms a trial of that packet with the plain word heard before it.
    U27 calls for the 'long' its short announced (k0003 1463.437). Z27 is
    'reform', the same bytes in another form, whatever came before (S3 1.850,
    3.100), and Y27 is 'yield': the receiver wants the turn."""
    if word == 'Y27':
        return 'yield'
    if word == 'Z27':
        return 'reform'
    # S2 63-86: V -> T -> T -> X retains c1, SL5's 203 source
    # bytes recut to SL4/141 then SL3/69. The pre-T plain word is
    # trial success; its opposite refuses the trial without byte credit.
    # Applying this to first-body T27 is inference. W27 opens no trial:
    # S2 37.460 V -> W -> X took the SF16 c2 and keyed new c3 at 44.960.
    if trial_success in ('X27', 'V27') and word in ('X27', 'V27'):
        return 'advance' if word == trial_success else 'reform'
    if word is None or word == heard:
        return 'repeat'
    return {'U27': 'long', 'T27': 'up', 'W27': 'down'}.get(word, 'advance')


ADVANCES = ('advance', 'up', 'down', 'long')


class State(StrEnum):
    ISS_LADDER = "ISS_LADDER"
    ISS_DATA = "ISS_DATA"
    ISS_HOLD = "ISS_HOLD"
    ISS_HANDBACK = "ISS_HANDBACK"
    ISS_GRANT = "ISS_GRANT"
    ISS_CLOSE = "ISS_CLOSE"
    IRS_ANSWER = "IRS_ANSWER"
    IRS_YIELD = "IRS_YIELD"
    IRS_BREAKIN = "IRS_BREAKIN"
    ISS_DATA_ACK = "ISS_DATA_ACK"
    IRS_CLOSE = "IRS_CLOSE"
    DOWN = "DOWN"


ISS_TURN = (State.ISS_LADDER, State.ISS_GRANT, State.ISS_DATA, State.ISS_DATA_ACK,
            State.ISS_HOLD, State.ISS_HANDBACK)


@dataclass(frozen=True)
class Proposal:
    kind: Kind
    stream_sample: int
    word: str | None = None
    value: int | None = None
    header: str = "A"
    payload: bytes = b""
    status: int = 0
    state: State | None = None
    index: int = 0
    repeat: bool = False
    ack_identity: tuple | None = None
    ack_reason: str | None = None
    retry_of: int | None = None
    peer_control: int | None = None
    responds_to: int | None = None
    chirp_slot: int = 0
    receive_epoch: int | None = None
    source_root: tuple | None = None
    purpose: str | None = None
    accepted_target: int | None = None
    current_slot: int | None = None
    current_slot_accepted: bool = True
    peer_watch_generation: int | None = None
    level: int | None = None
    final: bool = False
    control_run: 'ControlRun | None' = None


@dataclass(frozen=True)
class HeldAnswer:
    kind: Kind
    onset: int
    answer: Proposal
    context: dict
    generation: int
    acknowledged: bool = False
    # Read again after its taking word was keyed: the sender still repeats it.
    copy: bool = False


@dataclass(frozen=True)
class GrantReceiveOrigin:
    """History of an actual empty-grant receive exchange, not read authority."""
    context: object
    actual: Proposal
    receiver_generation: int
    turn_generation: int
    receive_epoch: int


@dataclass(frozen=True)
class PeerPhase:
    onset: int
    kind: Kind
    cycle: int
    generation: int
    identity: tuple


@dataclass(frozen=True)
class PeerWatch:
    onset: int
    cycle: int
    cfo_hz: float
    generation: int
    attempts: int = 0
    last_attempt: int | None = None


@dataclass(frozen=True)
class PendingV27:
    """A provisional word's response authority, independent of later keys."""
    response: RegisteredObservation
    answer: Proposal
    origin: Proposal
    receive_epoch: int
    peer_generation: int


@dataclass
class ControlRun:
    """Revocable word evidence and the protection displaced by its request."""
    words: tuple[RegisteredObservation, ...]
    phase: PeerPhase | None
    watch: PeerWatch | None
    consumed: int | None
    cycle: float
    next_offer_at: int | None
    receive_epoch: int
    peer_generation: int
    state: State
    response: RegisteredObservation | None = None


@dataclass(frozen=True)
class DataEpisode:
    serial: int
    first_key: int
    kind: Kind
    status: int
    field: bytes

    def matches(self, proposal):
        return (proposal.kind == self.kind and proposal.status == self.status
                and proposal.payload == self.field)


@dataclass(frozen=True)
class HeldWordYield:
    episode: DataEpisode
    response_at: int
    responds_to: int
    response_generation: int | None


@dataclass(frozen=True)
class ExhaustedHold:
    packet: Proposal
    word: str | None
    at: int


@dataclass
class KeyedAhead:
    """A packet proposed on the provisional read of the ack before it."""
    word_at: int
    word: str
    proposal: Proposal
    packet: Proposal
    repeats: int
    keyed: Proposal | None = None
    expired: bool = False
    refused: bool = False
    # FAILDOWN / audit 5, rows 7/11: copies of this successor's form.
    keyed_repeats: int = 0
    # Whether the keyed form is already a lower cut, and the onsets of the
    # Z27s heard for it: the first lowers a new packet, the second a cut.
    lowered: bool = False
    refusals: frozenset = frozenset()
    # Onset of the Y27 head answering the keyed packet: a request body, whose
    # rest runs past our next slot.
    asked_at: int | None = None


@dataclass(frozen=True)
class UnreadBody:
    packet: Proposal
    state: State
    heard: str | None
    taking: tuple[str, ...]


@dataclass
class CloseContext:
    reason: str | None
    terminal: bool
    queued: bytes
    inflight: bytes
    started: int
    wall_started: float
    end: int
    grants: int = 0
    resumed: bool = False
    generation: int | None = None
    emission: int | None = None
    first_request: int | None = None
    last_request: int | None = None
    grant_at: int | None = None
    receive_at: int | None = None
    progress_at: int | None = None
    peer_at: int | None = None
    held_word_yield: HeldWordYield | None = None
    expired_at: int | None = None
    head_at: int | None = None
    long_cycle: bool = False


class P4Turn:
    def __init__(
        self,
        outbox,
        adapter,
        *,
        fs=48000,
        data="none",
        long_level=3,
        normal_long=False,
        speed_ladder=True,
        after_t27_normal_short="up",
        probe_t27_normal_short=False,
        ladder_values=None,
        spug="queued",
        iss_u27="repeat",
        hold_cycles=6,
        prekey_lead=0.074,
        role="iss",
        app_done=False,
        managed_application=False,
        timing=P4Timing(),
        answer_offset=None,
        long_answer_offset=None,
        response_late_s=.035,
        breakin="stock",
        v53_hold=24,
        v27_run_hold=24,
        y27_first_body="c0",
        turn_entry="current",
        train_policy="repeat",
        wall_clock=monotonic,
        session_end=None,
        session_wall_end=None,
    ):
        if data not in ('none', 'body', 'chirp', 'long') or breakin not in ('stock', 'body', 'y27'):
            raise ValueError("unknown P4 data or break-in policy")
        if iss_u27 not in ('repeat', 'ack'):
            raise ValueError('unknown P4 ISS U27 policy')
        if long_level not in LONG_LADDERS or spug not in ('queued', 'off'):
            raise ValueError('unknown P4 long level or SPUG policy')
        self.normal_long = normal_long
        self.speed_ladder = speed_ladder
        if after_t27_normal_short not in ('same', 'up', 'announce', 'long'):
            raise ValueError('unknown P4 normal-short T27 policy')
        self.after_t27_normal_short = after_t27_normal_short
        self.probe_t27_normal_short = probe_t27_normal_short
        self.normal_level = 5
        self._probe_short_run = None
        self._probe_short_used = False
        self._probe_short_next = 0
        self._probe_short_seen = set()
        self._probe_resume_register = None
        self._probe_short_answer = None
        self.long_level = self._payload_level = long_level
        self.spug_policy = spug
        self.iss_u27 = iss_u27
        if ladder_values is not None and (not ladder_values or any(
                not isinstance(value, int) or not 0 <= value <= 63 for value in ladder_values)):
            raise ValueError('P4 ladder values must be a nonempty list of values 0..63')
        if y27_first_body not in ('c0', 'c1'):
            raise ValueError('unknown first body counter after a bare Y27')
        if turn_entry not in ('current', 'ladder'):
            raise ValueError('unknown P4 turn entry')
        self.turn_entry = turn_entry
        self._turn_body = self._turn_values = None
        self._walked = None
        self._walk_undo = self._walk_stale = None
        self._offering = False
        if v53_hold < 0:
            raise ValueError('P4 v53 hold bound must be nonnegative')
        if v27_run_hold < 0:
            raise ValueError('P4 V27 run hold bound must be nonnegative')
        if train_policy not in ("repeat", "passive"):
            raise ValueError("unknown P4 train policy")
        self.train_policy = train_policy
        self._register = 'V27'
        # (receive epoch, trial counter, plain word keyed before our T27).
        self._irs_trial = None
        self._acked_data = False
        self._heard = self._heard_prior = self._heard_at = self._answering = None
        self._plain_heard = 'V27'
        self._trial_success = None
        self._peer_emission_at = None
        self._grant_word = None
        self.keyed_ack = {}
        self.v53_hold = v53_hold
        self.v27_run_hold = v27_run_hold
        self.y27_first_body = y27_first_body
        self.fs = fs
        self.timing = timing
        if answer_offset is None:
            answer_offset = timing.ours(Kind.SHORT)
        if long_answer_offset is None:
            long_answer_offset = timing.ours(Kind.LONG)
        self.t = {Kind.SHORT: answer_offset, Kind.BODY: answer_offset, Kind.NORMAL: answer_offset,
                  Kind.LONG: long_answer_offset, Kind.CHIRP: long_answer_offset}
        self._repeat_shift = round(timing.repeat_shift_s*fs)
        self.response_late_s = response_late_s
        self.outbox = outbox
        self.adapter = adapter
        self.sf8_eligible = None
        # The driver supplies the receiver's acquired peer raster: onset, cycle,
        # and whether it stands for that one burst only.
        self.heard = lambda: None
        self.answer_raster = lambda: None
        self.answer_candidates = lambda: ()
        self._sf8_acks = {}
        self.ladder = ()
        if data in ('long', 'chirp'):
            self.ladder = (tuple(ladder_values) if ladder_values is not None else
                           LONG_LADDERS[long_level] if data == 'long' else LADDER_CHIRP)
        self.sends_data = data != 'none'
        self.data_kind = {'long': Kind.LONG, 'chirp': Kind.CHIRP}.get(data, Kind.BODY)
        self._payload_kind = self.data_kind
        self._restart_packet = None
        self._ladder_exit = None
        self._rung_word = None
        self._data_ahead = None
        self._unread_body = None
        self._data_uncertain_words = set()
        self._announced = False
        self._awaiting_peer_turn = False
        self._interrupted_peer = False
        self._peer_grant_request = None
        self.require_long_crc = self.sends_data
        self.hold_cycles = hold_cycles
        self.breakin = breakin
        self.lead = round(prekey_lead * fs)
        self.state = State.ISS_LADDER if role == "iss" else State.IRS_ANSWER
        self._callee_opening = None
        self._callee_body = False
        # Whether this turn, or the last one held, moved a byte; and whether we
        # gave one up that moved none.
        self._turn_moved, self._yielded = True, False
        self._request_loan = None
        self.index = 0
        self.counter = 0
        self._first_data = True
        self._train_initial_data = False
        self._word_yield = False
        self._data_refusals = {}
        # The word that cut the packet in hand to a lower form.
        self._cut_word = None
        self._ladder_returned = False
        self._chirp_origin = None
        self._last_chirp = None
        self.repeats = 0
        self.grants = 0
        self.breakins = 0
        self._peer_cycle = self.timing.cycle_s
        self.peer_phase = None
        self._announced_phase = None
        self._gateway_raster = None
        self._counter_raster = None
        self._gateway_listen = None
        self._gateway_listen_misses = 0
        self._gateway_first_data = False
        self._retake_reply_onset = None
        self._peer_present = False
        self.peer_watch = None
        self._peer_generation = 0
        self._peer_consumed = None
        self.unread = 0
        self._untaken_copy = None
        self._unread_candidate = self._new_packet_at = None
        self._withdrawn = None
        self.first_body = True
        self.app_done = app_done
        self.managed_application = managed_application
        self.application_deadline = None
        self.application_failure = None
        self.allow_breakin = True
        self.reason = None
        self.events = []
        self.pending = {}
        self._decided = set()
        self._dropped = set()
        self._deferred = None
        self._seen = set()
        self._next = None
        self.last = None
        self._data_packet = None
        self.exhausted_hold = None
        self._data_episode_serial = 0
        self._data_episode = None
        self._held_word_yield = None
        self.data_repeats = 0
        self._form_recut = None
        self._ladder_recut = None
        self._speculative = {}
        # The plain word before the T27 that led to v8-v11.
        self._idle_plain = None
        # The announcing short whose long or chirp is still owed.
        self._announcement = None
        self._hold_until = None
        self._hold_started = None
        self._offer_at = None
        self.next_offer_at = None
        self._slot_hold = None
        self._handback_attempted = False
        self._handback_pending = None
        self._handback_refusals = set()
        self._acked_idle = None
        self._blocked_redue = False
        self._rollback_until = None
        self._closing_failure = False
        self._close_resumed_in_peer_turn = False
        self.identification_closing = False
        self._refused_due = None
        self._resume_at = None
        self._close_refusals = 0
        self._peer_word = None
        self._peer_word_at = -1
        self._invited_at = None
        self._close_held_v27 = False
        # The word that took the close, and whether it is our turn's first packet.
        self._close_taken = None
        self._close_opens_turn = True
        self._taken_at = None
        # Our last packet the peer took with a word, as the receiver.
        self._received_at = None
        # Our last numbered packet known to be taken, by any answer.
        self._number_taken_at = None
        # Answers to our packets sent since, by sample: the word when it took
        # nothing, None when it may have.
        self._answers = {}
        self._close_alternates = False
        self._close_in_peer_turn = False
        self._requesting_epoch = None
        self.close_context = None
        self._peer_close_reply = None
        self.peer_close_keyed = None
        self.operator_close_requested = None
        self.operator_close_keyed = None
        self._close_pending = None
        self._refused_data_end = 0
        self._refused_offer = None
        self._grant_receive_origin = None
        self._late_rung_exit = None
        self._wall_clock = wall_clock
        self.session_end = session_end
        self.session_wall_end = session_wall_end
        self._close_candidates = {}
        self._clear_ack_wait()
        self._expired_acks = set()
        self._emissions = {}
        self.weak_ack = None
        self.weak_pairs = True
        self._weak_seen = set()
        self._last_body_ack = None
        self._held_answer = None
        self._accepted_proposal = None
        self._last_ack = None
        self.acked_counter = None
        self.link_events = []
        self._opening = False
        # Set by the radio while a robust-answered gateway still repeats its entry.
        self.call_held = False
        self._opening_unread_head = None
        self._opening_breakin_head = None
        self._opening_answer_head = None
        self._opening_hold = None
        self._v27_run = None
        self._peer_v27 = None
        self._held_v27_run = []
        self._held_v27_pending = None
        self._standing_ask = None
        self._offer_unanswered = None
        self._peer_heard = None
        self._last_take = -1
        self._peer_spans = set()
        self._run_cadence = None
        self._opening_wait = False
        self._opening_repeat = False
        self._opening_end = None
        self._opening_wall_end = None
        self._train_root = None
        self._train_wall_end = None
        self._train_active = False
        self._train_fallback = False
        self._train_fallback_keyed = False
        self._train_elapsed = -1
        self._train_keyed = {}
        self._train_heads = {}
        self._payload_ladder = self.ladder
        self._unsupported_copies = []
        self._unsupported_control = None
        self._opening_source = True
        self._opening_prefix = None
        self._opening_negotiated = False
        self._ladder_head_onset = None
        self._ladder_answered = None
        self._receive_epoch = 0
        self._clean_long = None
        self._receive_active = False
        self._receive_boundary = None
        self._root_epoch = {}
        self._observation_roots = {}
        self._accepted_roots = set()
        self._last_source_onset = None
        self._emission_epoch = {}
        self._handoff_ticket = None
        self._granted = None
        self._receipt = None
        self._body_long_receipt = None
        self._body_cut = 0
        self._body_read_at = None
        self._read_after_body = None
        # Shorts lead the peer from its BODY to a long that sends it again.
        self._body_in_ladder = False
        self._negotiation = 0
        self._control_roots = {}
        self._v49_root = None
        self._handoff_root = None
        self._slot_decision = None
        self._slot_keyed = None
        self._slot_backlog = []

    @property
    def close_held(self):
        return self._close_pending is not None

    @property
    def armed_slot(self):
        return self._slot_decision.slot if self._slot_decision is not None else None

    @property
    def decision_view(self):
        return self._slot_decision.view if self._slot_decision is not None else self

    def arm(self, slot, *, now=None, peer_present=False):
        from .p4slot import SlotDecision
        if (self._slot_keyed is not None and slot <= self._slot_keyed
                or self.last is not None and slot <= self.last.stream_sample):
            return None
        if self._slot_decision is not None:
            if self.armed_slot != slot:
                raise ValueError('another slot is armed')
            return self._slot_decision.proposal
        # Rules 1/3: preparation owns no retry or credit; the actual key
        # owns the selected decision.
        staged = SlotDecision(self, slot, slot-self.lead if now is None else now, peer_present)
        if staged.proposal is None:
            return None
        staged.observations, self._slot_backlog = self._slot_backlog, []
        self._slot_decision = staged
        return staged.proposal

    def replace(self, slot, observations=(), *, now, publishable, prepare=None):
        staged = self._slot_decision
        if staged is None or staged.slot != slot:
            raise ValueError('slot is not armed')
        arrivals = tuple((self._opened(reg), completed) for reg, completed in observations)
        clocks = [completed for _, completed in arrivals]
        if staged.observations:
            clocks.insert(0, staged.observations[-1][1])
        if any(completed > now for completed in clocks) or clocks != sorted(clocks):
            raise ValueError('observations must complete in clock order before publication')
        staged.observations.extend(arrivals)
        # Rule 1: an expired admission cannot borrow the next raster's budget.
        if now > slot or not publishable():
            return staged.proposal
        view, effects, proposal = staged.replacement(self, now)
        if proposal is None or not view._can_key(proposal):
            return staged.proposal
        if prepare is not None and not prepare(proposal):
            return staged.proposal
        if not publishable():
            return staged.proposal
        staged.view, staged.effects, staged.proposal = view, effects, proposal
        staged.accepted = len(staged.observations)
        return proposal

    def cancel_slot(self, *, replay=True):
        staged, self._slot_decision = self._slot_decision, None
        pending, self._slot_backlog = self._slot_backlog, []
        if staged is not None:
            pending.extend(staged.observations)
        if replay:
            for reg, completed in pending:
                self.observe(reg, now=completed)
        else:
            self._slot_backlog = pending

    def answer_refused_reads(self):
        """Apply the reads a refused request's slot kept, if one is a peer body;
        the onset of the last such body."""
        # Row 22 / WS8EOC-40 12-12 19:01Z: the body at 34.112 was read while the
        # refused 33.789 request was armed, and waited there until 37.425. A
        # refused close leaves the body it met there too (VE3KPG-40 12-23 20:05Z).
        if (self.state not in (State.IRS_BREAKIN, State.ISS_CLOSE) and not self.close_held
                or self._slot_decision is not None):
            return None
        asked = max((reg.observation.stream_sample for reg, _ in self._slot_backlog
                     if reg.observation.kind == Kind.BODY and reg.observation.frame is not None
                     and not reg.observation.provisional
                     and reg.outcome in (Registered.NEW, Registered.CONFIRMED, Registered.ENRICHED)),
                    default=None)
        if asked is not None:
            self.cancel_slot()
        return asked

    def _clear_opening_credit(self):
        self._opening_source = False
        self._opening_prefix = None
        self._opening_negotiated = False

    def _cancel_credit(self, reason):
        if self._receipt is not None:
            self.adapter.cancel(self._receipt, reason)
            self._receipt = None
        self._body_long_receipt = None
        self._opening_prefix = None
        self._opening_negotiated = False
        self._negotiation = 0
        self._v49_root = None

    def _close_receive_epoch(self, reason, *, terminal=False, preserve_source=False,
                             requesting=False):
        self._untaken_copy = self._unread_candidate = None
        self._announced_phase = None
        self._irs_trial = None
        # Row 39's clean run belongs to this receive turn.
        self._clean_long = None
        self._probe_short_run = None
        self._held_v27_pending = None
        self._held_v27_run.clear()
        self.adapter.end_epoch(self._receive_epoch, reason, terminal=terminal,
                               preserve_source=preserve_source, requesting=requesting)
        self._requesting_epoch = self._receive_epoch if requesting else None
        self._receive_active = False
        if not preserve_source:
            self._receipt = None
            self._body_long_receipt = None
        self._opening_prefix = None
        self._opening_negotiated = False
        self._negotiation = 0
        self._control_roots.clear()
        self._v49_root = None
        self._handoff_root = None
        self.pending.clear()
        self._deferred = None
        self._held_answer = self._accepted_proposal = None
        if self._next is not None and self._next.receive_epoch is not None:
            self._next = None
        self._last_source_onset = None
        self._handoff_ticket = self._granted = None
        self._receive_boundary = (self.last.stream_sample if self.last else self._receive_boundary)
        self._last_ack = self._last_body_ack = None
        self.acked_counter = None

    def _open_receive_epoch(self, onset):
        self._untaken_copy = self._unread_candidate = None
        self._announced_phase = None
        self._irs_trial = None
        # Row 39's clean run cannot carry across a change of turn.
        self._clean_long = None
        self._probe_short_run = None
        # Row 7's sender hold cannot own the peer's receive turn.
        self.exhausted_hold = None
        self._held_v27_pending = None
        self._held_v27_run.clear()
        self._held_answer = self._accepted_proposal = None
        self._receive_epoch += 1
        body_long = self._body_long_receipt == self._receipt and self._receipt is not None
        self._receipt = self.adapter.begin_epoch(self._receive_epoch)
        self._body_long_receipt = self._receipt if body_long else None
        self._receive_active = True
        self._receive_boundary = onset
        self._last_source_onset = None
        self._opening_source = self._opening_source and self._receive_epoch == 1
        if self._next is not None and self._next.receive_epoch is not None:
            self._next = None

    def _source_root(self, reg):
        obs = reg.observation
        prior = self._observation_roots.get(id(reg.replaced)) if reg.replaced else None
        root = prior[1] if prior is not None and prior[0] is reg.replaced else None
        if root is None and reg.replaced:
            root = (reg.replaced.kind, reg.replaced.stream_sample)
        if root is None:
            root = (obs.kind, obs.stream_sample)
        self._observation_roots[id(obs)] = obs, root
        return root

    def _counter_reply(self, reg):
        # Row 28: k0003 1534.261-1535.188 and VE3KPG 18:15Z
        # 48.414 counter again; our ungranted data body is still a request.
        obs = reg.observation
        target = self._emissions.get(reg.responds_to)
        return (self.breakin == 'stock' and obs.kind == Kind.BODY
                and target is not None and target.kind == Kind.BODY
                and (target.state == State.IRS_BREAKIN and target.status == 0x40
                     or target.purpose == 'counter-body'
                     or target.state == State.ISS_DATA_ACK and self._data_packet is not None
                     and target.payload == self._data_packet.payload
                     and target.status == self._data_packet.status)
                and self._emission_epoch.get(reg.responds_to) == self._receive_epoch
                and self._in_answer_slot(obs.stream_sample, target))

    def _counter_head(self, reg):
        obs = reg.observation
        request = self._emissions.get(reg.responds_to)
        return (obs.kind == Kind.WORD and obs.word == 'Y27'
                and not obs.provisional and not obs.weak and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED)
                and request is not None and request.kind == Kind.BODY
                and request.state == State.IRS_BREAKIN
                and self._in_answer_slot(obs.stream_sample, request))

    def _accept_source(self, reg, *, handoff=False, retake=False):
        obs = reg.observation
        root = self._source_root(reg)
        target = self._emissions.get(reg.responds_to)
        ordinary_reply = (obs.kind == Kind.BODY and target is not None
                          and target.state in ISS_TURN and target.kind != Kind.WORD
                          and self._emission_epoch.get(reg.responds_to) == self._receive_epoch)
        close_reply = (self.close_context is not None and self.state == State.ISS_CLOSE
                       and obs.kind == Kind.BODY and target is not None
                       and target.state == State.ISS_CLOSE
                       and reg.responds_to == self.close_context.emission)
        # Rows 22/28: VE3KPG-40 12-13 18:15Z's FS Y body at 46.564
        # still belongs to our 45.640 request after the 47.489 retry keys.
        counter_reply = self._counter_reply(reg)
        # A repeated empty goodbye needs no open source epoch.
        close_repeat = (self.state == State.IRS_CLOSE and obs.kind == Kind.CHIRP
                        and obs.frame is not None and obs.frame.status.protocol == 1
                        and not source_payload(obs.frame.status, obs.frame.data))
        epoch = self._root_epoch.get(root)
        fresh = epoch is None
        if epoch is None:
            epoch = self._receive_epoch
            self._root_epoch[root] = epoch
        if (epoch != self._receive_epoch or root in self._accepted_roots
                or not self._receive_active and self._receive_epoch > 0
                and not (handoff and fresh or ordinary_reply or close_reply or counter_reply or close_repeat)
                or reg.outcome not in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED)
                or obs.frame is None or obs.provisional or obs.weak or obs.unexpected
                or self._receive_boundary is not None and obs.stream_sample < self._receive_boundary
                and not counter_reply
                or self._last_source_onset is not None
                and obs.stream_sample < self._last_source_onset
                or reg.responds_to in self._emission_epoch
                and self._emission_epoch[reg.responds_to] != self._receive_epoch
                and not retake
                and reg.responds_to != self._handoff_ticket
                and not (self._awaiting_peer_turn and target is not None and target.final)
                and not (self._receive_epoch == 0 and obs.kind == Kind.BODY
                         and self._emission_epoch[reg.responds_to] == 1)):
            return False, root
        return True, root

    def expected_words(self):
        """A sender takes any word that differs from the last it heard, so
        behind our own packets every word is looked for."""
        if (self.state == State.ISS_LADDER and self.index < len(self.ladder)
                or self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                and self._data_packet is not None
                or self.state == State.IRS_BREAKIN and self._data_packet is not None
                and self._data_packet.purpose == 'counter-body'
                or self.state == State.ISS_CLOSE):
            return set(p4words.STEPS)
        words = {'Y27', 'V27', 'X27', 'Z27'}
        if self.state == State.IRS_BREAKIN and self._invited():
            words.add('W27')
        return words

    def seed_callee_opening(self):
        """The called side of the opening behind P2 entry 7: no short taken yet."""
        self._callee_opening = -1, None

    def _callee_answer(self, reg, due, now):
        """Our key for the caller's opening shorts; None once the opening is over.

        NC3Z to KJ5XF (14120 kHz, 2026-12-11 15:51:53Z): T27 to v6, and its
        first text in a Y27 body at counter 0 on v9, the changed value. The
        same value again says the T27 went unread and draws the next register
        word: a body would lie over the caller's next slot. v38 ends the opening
        an acknowledged P1 request keys, and its caller waits there for our
        first body whether or not we read the v7 before it."""
        obs = reg.observation
        previous, onset = self._callee_opening
        if LADDER_MEANING.get(obs.value) != 'opening':
            self._callee_opening = None
            return None
        if onset is not None and abs(obs.stream_sample-onset) < self.fs//10:
            return self._next or self.last
        late = self._decision_late(now, due)
        changed = obs.value == 38 or previous not in (-1, obs.value)
        text = self.allow_breakin and self._bytes_waiting()
        if changed and late and text:
            # The body keys on the caller's repeat of this value.
            return None
        self._callee_opening = (None if changed and obs.value != 38
                                else (obs.value, obs.stream_sample))
        if changed and text:
            self._begin_data_turn(due)
            self._callee_body = True
            return self._next
        if previous == obs.value == 38 and not late:
            # Nothing to say: the turn is the caller's.
            self._body(due, 0x40, State.ISS_GRANT)
            return self._next
        word = ('T27' if previous == -1 else
                ack_word(self._register, 'taken') if previous == obs.value else
                self._short_word(obs))
        answer = Proposal(Kind.WORD, due, word=word, state=self.state,
                          peer_control=obs.value, responds_to=obs.stream_sample)
        if late:
            self._hold_control(reg, answer)
        else:
            self._next = answer
        return answer

    def seed_opening(self, emissions, observations, *, values=None):
        if not emissions:
            return
        self._opening = True
        self._opening_repeat = False
        self.ladder = tuple(values or [e["value"] for e in emissions if e.get("value") is not None] or (7, 38))
        self.state = State.ISS_LADDER
        self.index = 0
        for entry in emissions:
            proposal = Proposal(Kind.SHORT, entry['audio_start'], value=entry.get('value', 38),
                                header=entry.get('header', 'A'), state=State.ISS_LADDER)
            self._emissions[proposal.stream_sample] = proposal
            self._emission_epoch[proposal.stream_sample] = self._receive_epoch + 1
        self.last = proposal
        # Rule 3 / N5TW 12-16 21:17Z: T27 answers the v38 actually
        # keyed, even without an earlier X27 to v7. No stock v38/T27 tape.
        if proposal.value == 38:
            self.index = self.ladder.index(38)
        self._train_root = next(
            e['audio_start'] for e in emissions if e.get('value', 38) == proposal.value)
        self._opening_end = (min(self._train_root + round(10*self.timing.cycle_s*self.fs),
                                 self.session_end)
                             if proposal.value == 38 and self.session_end is not None else
                             self._train_root + round(10*self.timing.cycle_s*self.fs)
                             if proposal.value == 38 else None)
        first = next((e for e in emissions if e.get('value') == self.ladder[0]), None)
        answer = next((o.word for o in observations if o.word in p4words.STEPS
                       and sender_reaction(None, o.word) in ADVANCES and not o.provisional
                       and self._in_answer_slot(o.stream_sample, self._emissions[first['audio_start']])),
                      None) if first and self.last.value != self.ladder[0] else None
        if answer is not None:
            self.index, self._heard = 1, answer

    def _peer_key(self, kind):
        # An offset trial shifts the original key-based guards by the same amount.
        return self.timing.peer_key(kind) + (self.t[kind] - self.timing.ours(kind))

    def _in_answer_slot(self, at, target, *, repeated=False, keyed=False):
        late = self.response_late_s
        if keyed:
            delta = at - self.answer_at(target.stream_sample, target.kind)
        else:
            offset = self.timing.theirs(target.kind)
            if target.kind in (Kind.LONG, Kind.CHIRP):
                offset = self._peer_key(target.kind)
                late = max(late, self.timing.theirs(target.kind) + LONG_RESPONSE_LATE_S - offset)
            delta = at - target.stream_sample - round(offset*self.fs)
            late += self.timing.path_s
        early, late = round(.035*self.fs), round(late*self.fs)
        if repeated:
            if delta < -early:
                return False
            cycle = round(self.timing.period(target.kind)*self.fs)
            delta -= round(delta/cycle)*cycle
        return -early <= delta <= late

    def reply_pending_before(self, boundary, now, incoming=None, *, exclude_reply=None):
        if now >= boundary + round(self.timing.reply_drain()*self.fs):
            return False
        packets = [(p.get('body') or p.get('word'), p.get('accepted'))
                   for s, p in self.pending.items() if s not in self._decided]
        if incoming is not None:
            packets.append((incoming, incoming.frame is not None))
        for packet, accepted in packets:
            if (packet is None or packet.stream_sample >= boundary
                    or packet.kind == Kind.WORD and packet.word not in ('Y27', 'BREAKIN')):
                continue
            kind = Kind.BODY if packet.kind == Kind.WORD else packet.kind
            span = (self._peer_key(kind) + WORD_HORIZON_S + self.timing.path_s
                    + (self.timing.period(kind) if accepted else 0))
            if now < packet.stream_sample + round(span*self.fs):
                return True
        if self._deferred is not None:
            sample, pending = self._deferred
            if sample < boundary and now < pending['due'] + round(WORD_HORIZON_S*self.fs):
                return True
        for reply in (self._next, self.last):
            if reply is None or reply is exclude_reply:
                continue
            source = reply.accepted_target if reply.accepted_target is not None else reply.current_slot
            if source is None and self._accepted_proposal is not None and reply is self._next:
                source = self._accepted_proposal[1]
            span = WORD_HORIZON_S if reply.kind == Kind.WORD else self.timing.period(reply.kind)
            if (source is not None and source < boundary
                    and now < reply.stream_sample + round(span*self.fs)):
                return True
        return False

    def _close_expired(self, now, incoming=None):
        ctx = self.close_context
        if ctx is None:
            return False
        if (self._gateway_raster is not None and incoming is not None
                and not incoming.weak and not incoming.unexpected):
            return False
        if ctx.expired_at is None:
            if now < ctx.end and self._wall_clock() - ctx.wall_started < CLOSE_TIMEOUT_S:
                return False
            ctx.expired_at = min(now, ctx.end)
        if self.reply_pending_before(ctx.expired_at, now, incoming):
            return False
        self.link_down('close deadline')
        return True

    def _resume_close(self, now, *, exact=False, reply_to=None):
        ctx = self.close_context
        if (ctx is None or ctx.resumed or self.state == State.DOWN
                or ctx.expired_at is not None
                and (reply_to is None or reply_to >= ctx.expired_at)):
            return
        ctx.resumed = True
        self._next = self._deferred = None
        self.pending.clear()
        self._blocked_redue = False
        due = now if exact else (max(now + self.lead, self.next_raster(now))
                                 if self.last else now + self.lead)
        granted = self._emissions.get(ctx.grant_at)
        # VE3KPG 1116 76.614: after our V27 grant the peer keyed its empty 0x40
        # and went on keying every 1.25 s through our 0x20 body and v37s. A
        # word grant hands over the turn, so the close asks for it back.
        word_grant = exact and granted is not None and granted.kind == Kind.WORD
        if word_grant or not exact and self._peer_holds_turn(now):
            # K4MSU 05:05Z 88.781: a 0x20 keyed into the peer's own ISS slots.
            # The close asks for the turn first, and keys 0x20 once granted.
            self._closing_failure = self._close_resumed_in_peer_turn = True
            self.state = State.IRS_CLOSE
            self._break_in(due)
            return
        self._body(due, 0x20, State.ISS_CLOSE)
        self._next = replace(self._next, current_slot=reply_to)

    def _close_resumes(self, ctx, now):
        """A granted close resumes 5 s after the peer we granted last showed it
        still holds the ISS seat, and two cycles before either close deadline,
        sample or wall clock, when no answer to it is owed: an owed answer is
        keyed, and a peer that keeps sending ends on the deadline. A peer still
        keying its turn is asked for it (`_resume_close`), as over K4MSU's
        05:05Z shorts.

        VE3KPG 11-25 14:00Z keyed normals every cycle after our 101.282 grant,
        unread, and the close resumed 5 s after the grant over them. A peer's
        robust shorts in its turn do not hold the close off: it asks for the
        turn over them, as over K4MSU's 05:05Z shorts."""
        start = ctx.progress_at or ctx.grant_at or ctx.receive_at
        if start is None:
            return False
        # Two of whichever cycle our next key waits on: a long peer's answer
        # slots are 3.75 s apart.
        margin = 2 * (self.peer_phase.cycle if self._long_peer_open() else round(self.timing.cycle_s*self.fs))
        quiet = max(start, ctx.peer_at or start)
        if now >= quiet + 5*self.fs:
            return True
        owed = (self._deferred is not None
                or any(s not in self._decided for s in self.pending)
                or self._next is not None and (self._next.current_slot_accepted
                                              or self._next.current_slot is not None))
        return not owed and (
            now >= ctx.end - margin
            or self._wall_clock() - ctx.wall_started >= CLOSE_TIMEOUT_S - margin/self.fs)

    def _close_request(self, reg):
        ctx = self.close_context
        obs = reg.observation
        if (ctx is None or self.state != State.ISS_CLOSE or ctx.grants
                or ctx.emission is None or reg.responds_to != ctx.emission
                or ctx.generation != self._peer_generation
                or reg.outcome in (Registered.DUPLICATE, Registered.EXPIRED,
                                   Registered.CONTRADICTED)
                or obs.weak or obs.unexpected):
            return False
        target = self._emissions.get(ctx.emission)
        if target is None or target.state != State.ISS_CLOSE:
            return False
        if (self._last_source_onset is not None
                and ctx.emission < self._last_source_onset < obs.stream_sample):
            return False
        first = ctx.emission + round(self.timing.theirs(Kind.SHORT) * self.fs)
        cycle = round(self.timing.cycle_s * self.fs)
        slot = round((obs.stream_sample - first) / cycle)
        if (not 0 <= slot <= 2
                or not self.timing.in_window(obs.stream_sample - first - slot * cycle, self.fs)
                or obs.stream_sample > min(ctx.end, first + 2 * cycle + round(.810 * self.fs))):
            return False
        if slot and ctx.first_request is None:
            return False
        if obs.kind == Kind.WORD:
            if obs.word not in (None, 'BREAKIN', 'Y27'):
                return False
        elif (obs.kind != Kind.BODY or obs.frame is None
              or not empty_turn(obs.frame.status, obs.frame.data)):
            return False
        if slot == 0 and ctx.first_request is None:
            ctx.first_request = obs.stream_sample
        ctx.last_request = obs.stream_sample
        self._close_candidates[obs.stream_sample] = ctx.emission
        return True

    @staticmethod
    def _bare_word(obs):
        return obs.kind == Kind.WORD and (obs.extent_s is None or obs.extent_s <= .50)

    def _retire_data_episode(self):
        self._data_episode = None
        self._held_word_yield = None

    def _clear_held_word_yield(self):
        self._held_word_yield = None
        if self.close_context is not None:
            self.close_context.held_word_yield = None

    def _requeue(self):
        # Row 7's hold belongs to the outstanding packet, not requeued bytes.
        self.exhausted_hold = None
        self.weak_ack = None
        self._data_uncertain_words.clear()
        self.outbox.requeue()

    def withdraw_data(self):
        """Nothing queued has a use any more: a receiving station takes back
        its loan too, so no request for the turn cuts off what the peer is
        saying. A sender's packet keeps its answer."""
        if self.state in ISS_TURN or self.close_context is not None:
            return
        if self.outbox.inflight and self.armed_slot is None:
            self._requeue()
        self.outbox.arq.clear_unsent()

    def _body_ack(self, reg):
        if reg.peer_watch_generation is not None or reg.outcome == Registered.DUPLICATE:
            return False
        if not self._current_response(reg):
            return False
        target = self._emissions.get(reg.responds_to)
        return (target is not None and self._data_packet is not None
                and target.kind == self._data_packet.kind
                and target.stream_sample >= self._data_packet.stream_sample
                and target.status == self._data_packet.status
                and target.payload == self.outbox.inflight)

    def _settle_unread_body(self, reg, now):
        held, obs = self._unread_body, reg.observation
        if (held is None or obs.kind != Kind.WORD or obs.provisional
                or obs.weak or obs.unexpected or obs.word not in held.taking
                or reg.outcome in (Registered.EXPIRED, Registered.DUPLICATE)
                or reg.peer_watch_generation is not None or not self._current_response(reg)):
            return False
        target = self._emissions.get(reg.responds_to)
        if (self.state != State.ISS_LADDER or target is not held.packet
                or not self._in_answer_slot(obs.stream_sample, target)
                or self._turn_body is not held.packet or self.outbox.inflight):
            return False
        # Rows 1/6/10/33, rule 3: VE3KPG 12-17 14:46:09Z and
        # 15:39:29Z's late taking word owns the BODY; v13 already counted it.
        if self.outbox.transfer(len(held.packet.payload)) != held.packet.payload:
            raise RuntimeError('unread P4 body source changed before credit')
        self._unread_body = None
        self._turn_body = self._turn_values = None
        self._data_packet, self._first_data = held.packet, True
        self.state = held.state
        self._heard, self._heard_at = held.heard, None
        self._clear_ack_wait()
        self._speculative.pop(obs.stream_sample, None)
        self.link_events.append(dict(event='IssAck', at=obs.stream_sample,
            responds_to=reg.responds_to, word=obs.word, heard=held.heard, verdict='ack'))
        self._after_data_ack(obs, self.next_raster(now), advance_counter=False)
        return True

    @staticmethod
    def _current_response(reg):
        if reg.response_generation is None:
            return True
        owner = reg.response_owner
        lease = owner.train_lease if owner is not None else None
        if lease is not None:
            return ((reg.response_generation == lease.generation
                     and reg.responds_to == lease.active)
                    or owner._answered_response(reg, reg.response_generation))
        if owner is not None and owner._answered_response(reg, reg.response_generation):
            return True
        obs = reg.observation
        # A decoded BODY replaces its Y27 head and revokes the lease during
        # registration. That revocation must not revoke this replacement too.
        head = owner._classification(obs.stream_sample) if owner is not None else None
        return (owner is not None and obs.kind == Kind.BODY and obs.frame is not None
                and reg.outcome == Registered.ENRICHED and head is not None
                and head.word == 'Y27' and not head.provisional
                and owner._train_generation == reg.response_generation + 1
                and owner._responds_to.get(obs.stream_sample) == reg.responds_to
                and any(current is obs for current in owner.observations))

    def offers_turn(self):
        return (self.state in (State.ISS_GRANT, State.IRS_BREAKIN) and self.last is not None
                and self.last.kind == Kind.BODY and self.last.state == self.state
                and (not self.last.payload or self.last.purpose == 'gateway-irs'))

    def grant_unconfirmed(self):
        """Our turn's first short is prepared on a provisional grant."""
        return any(prior in (State.IRS_BREAKIN, State.ISS_GRANT)
                   for prior, *_ in self._speculative.values())

    def _grant_ack(self, reg):
        target = self._emissions.get(reg.responds_to)
        return (target is not None and target is self.last and self.offers_turn()
                and not (self.close_context is not None
                         and target.stream_sample < self.close_context.started))

    def _request_copy(self, request):
        """The request on the air is the copy keyed one slot behind `request`,
        which went out because the answer to `request` was read too late."""
        last = self.last
        return (request is not None and request is not last and self.offers_turn()
                and (request.kind, request.status, request.state, bool(request.payload))
                == (last.kind, last.status, last.state, False)
                and abs(last.stream_sample - request.stream_sample
                        - round(self.timing.period(Kind.BODY)*self.fs)) <= round(.035*self.fs))

    def _granted_request(self, reg):
        """The request of ours this word answers: the one on the air, or the
        one a slot before it. K4MSU 40 m 12-10 17:28Z read the V27 at 47.860
        that granted its request at 46.935 only after the slot at 48.185 was
        decided; the gateway keeps V27 on the air for the v13 it is owed
        (K4MSU 80 m 12-10 09:12Z, 35 copies)."""
        target = self._emissions.get(reg.responds_to)
        if self._grant_ack(reg):
            return target
        if (self._request_copy(target) and not reg.observation.provisional
                and self.close_context is None):
            return target
        return None

    def _bytes_waiting(self):
        return bool(self.outbox.inflight) or self.outbox.queued and self.allow_breakin

    def _counter_bytes_waiting(self):
        # A refused packet still needs a grant to resume its turn. Recutting
        # it as a counter would cover the peer's next short.
        return self._bytes_waiting() and self.outbox.arq.tx_acked_bytes >= self._refused_data_end

    def _turn_data_ready(self):
        """Actual eligible output, including bytes lent to an unacked packet."""
        return self.sends_data and self.allow_breakin and self._bytes_waiting()

    def _peer_data_complete(self):
        """A checked offer or idle, independent of the request waveform."""
        phase = self.peer_phase
        if (phase is None or phase.generation != self._peer_generation
                or phase.kind not in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)):
            return False
        identity = phase.identity[2:]
        held = self._held_answer
        if held is not None and held.onset > phase.onset:
            # BODY reception can supersede an offer without setting a new
            # normal/long phase. Its unfinished source still owns the turn.
            identity = held.answer.ack_identity
        if identity is None:
            return False
        status, field = Status.from_byte(identity[0]), identity[1]
        return (status.protocol == 2
                or status.protocol == 0 and not source_payload(status, field))

    def update_application_progress(self, deadline, expired=False, failure_reason=None):
        if self.app_done:
            if expired and failure_reason:
                self.application_failure = self.reason = failure_reason
                if self.close_context is not None:
                    self.close_context.reason = failure_reason
            return
        self.application_deadline = deadline
        if expired:
            self.application_failure = failure_reason or 'application progress timeout'

    def _application_limits(self, now):
        if not self.managed_application:
            return False
        # Standing rule "never fix a stall by disconnecting": an arm
        # ceiling cannot initiate close while the application is still live.
        if (self.app_done or self.close_context is not None) and (self.session_end is not None and now >= self.session_end
                or self.session_wall_end is not None and self._wall_clock() >= self.session_wall_end):
            if self.state != State.DOWN:
                self.link_down('session ceiling')
            return True
        if (not self.app_done
                and (self.application_failure is not None or self.application_deadline is not None
                     and self._wall_clock() >= self.application_deadline)):
            self.finish_application(now, failure=self.application_failure or 'application progress timeout')
        return self.state == State.DOWN

    @property
    def _handback_offer_open(self):
        return self._handback_attempted and (self.managed_application or self._hold_until is not None)

    def _clear_offer(self):
        self._offer_at = None
        if self.peer_watch is None and self.state != State.IRS_ANSWER:
            self.next_offer_at = None
        self._handback_pending = None

    def revoke_peer_watch(self):
        if self.peer_watch is not None:
            self.peer_watch = None
            self.next_offer_at = None

    def _long_peer_open(self):
        return self.peer_phase is not None and self.peer_phase.kind in (Kind.LONG, Kind.CHIRP)

    def peer_packet_fits(self, proposal, length):
        # Rule 1: even an admission-expired read retains its measured
        # peer span; rejected source policy cannot authorize overlap.
        queued = self._slot_backlog + (self._slot_decision.observations
                                      if self._slot_decision is not None else [])
        for reg, _ in queued:
            obs = reg.observation
            if (obs.kind in DATA_KINDS and not obs.provisional and obs.frame is not None
                    and reg.outcome not in (Registered.EXPIRED, Registered.CONTRADICTED)
                    and proposal.stream_sample < obs.stream_sample
                        + round(max(obs.duration_s, obs.extent_s or 0)*self.fs)
                    and proposal.stream_sample+length > obs.stream_sample):
                return False
        # Rule 1: WS8EOC-40 12-13 19:02Z normals at 19.110 onward
        # crossed our 18.785 body. Retiring a raster cannot erase RF.
        spans = list(self._peer_spans)
        view = self.decision_view
        if view is not self:
            spans.extend(view._peer_spans)
        # Rules 1/6 / W05 05:24Z: a confirmed Y27 owns its pending
        # body until a measured bare-word extent excludes that body.
        heads = {}
        # Rule 1 / W05 05:24Z: publication expiry cannot release
        # Y27's measured body span; a later bare-word extent still can.
        for reg in [*view.events, *(reg for reg, _ in queued)]:
            if reg.replaced is not None:
                heads.pop(reg.replaced.stream_sample, None)
            if reg.observation.kind == Kind.WORD:
                heads[reg.observation.stream_sample] = reg
        spans.extend((o.stream_sample, o.stream_sample + round((o.extent_s or .796)*self.fs))
                     for r in heads.values() if (o := r.observation).word == 'Y27'
                     and (o.extent_s is None or o.extent_s > .50)
                     and not o.provisional and not o.weak and not o.unexpected
                     and not any(abs(start-o.stream_sample) <= round(.035*self.fs)
                                 for start, _ in self._peer_spans)
                     and r.outcome not in (Registered.EXPIRED, Registered.CONTRADICTED))
        return not any(proposal.stream_sample < end and proposal.stream_sample + length > start
                       for start, end in spans)

    def peer_span_fits(self, proposal, length, allowance, *, packet_raster=None):
        """Whether a key clears the peer's bursts: the one last heard on its
        raster, before any CRC, and the checked phase's own."""
        if self._slot_decision is not None:
            view = self.decision_view
            return (self.peer_packet_fits(proposal, length)
                    and view.peer_span_fits(proposal, length, allowance,
                        packet_raster=packet_raster or self._staged_short_raster(view)))
        if not self.peer_packet_fits(proposal, length):
            return False
        phase = self.peer_phase
        heard = packet_raster or self.heard()
        if heard is not None and self._normal_offer_standing():
            heard = (heard[0], round(self.timing.cycle_s*self.fs), *heard[2:])
        live = phase is not None and phase.generation == self._peer_generation
        long = live and phase.kind in (Kind.LONG, Kind.CHIRP)
        latest_reg = max(reversed(self.events),
                         key=lambda r: r.observation.stream_sample, default=None)
        latest = latest_reg.observation if latest_reg is not None else None
        if latest is not None and latest.kind == Kind.WORD and latest.word == 'Y27':
            # Row 28 / rule 1: WS8EOC 15:29Z's three-sample head
            # refinement does not supersede its checked counter's span.
            counter = next((r for r in reversed(self.events)
                            if r.observation.kind == Kind.BODY and r.observation.frame is not None
                            and abs(r.observation.stream_sample-latest.stream_sample)
                            <= round(.035*self.fs)), None)
            if counter is not None:
                latest_reg, latest = counter, counter.observation
        checked = (latest_reg is not None and latest_reg.outcome in (
                       Registered.NEW, Registered.CONFIRMED, Registered.ENRICHED, Registered.EXTENDED)
                   and not latest.provisional and not latest.weak and not latest.unexpected)
        request = self._emissions.get(latest_reg.responds_to) if latest_reg is not None else None
        reply = (checked and (latest.kind == Kind.BODY and latest.frame is not None
                              or self._counter_head(latest_reg))
                 and request is not None and request.state == State.IRS_BREAKIN
                 and self._in_answer_slot(latest.stream_sample, request))
        word = (checked and latest.kind == Kind.WORD
                and latest.word in p4words.STEPS and self._bare_word(latest)
                and self._on_peer_carrier(latest)
                and (latest.extent_s is not None and latest.extent_s >= .240
                     or latest.word_span_supported or latest.symbols_read == 27))
        if ((word or reply)
                and (not live or latest.stream_sample > phase.onset)
                and (heard is None or latest.stream_sample >= heard[0])):
            # Rule 1/rows 22/46: WS8EOC 18:21Z V27 at 57.860 ends the
            # 38.510 long prediction; its word still protects its actual span.
            end = latest.stream_sample + round((latest.extent_s or latest.duration_s)*self.fs)
            if (proposal.stream_sample < end
                    and proposal.stream_sample+length > latest.stream_sample):
                return False
            heard, long = None, False
            live = False
        # The first request after a short packet is the body gateways grant
        # (WS8EOC 11-28). Only a burst heard since can stand in its way.
        if heard is None and not long:
            return True
        # With no queued uplink the invited answer is an ISS_GRANT body;
        # it has the same physical answer slot as the IRS_BREAKIN request.
        invited = (proposal.kind == Kind.BODY
                   and proposal.state in (State.IRS_BREAKIN, State.ISS_GRANT) and self._invited())
        # Row 47's terminal break-in borrows the sender's next slot just as
        # an invited request does. Actual received spans still veto it above.
        invited |= (getattr(self, '_operator_end', False) and proposal.kind == Kind.BODY
                    and proposal.state == State.ISS_CLOSE)

        def clears(onset, cycle, burst_heard, once=False):
            # Both packet cycles leave the same receive/answer gap: reserve the
            # first .840 s of a short and 3.340 s of a long, plus placement slack.
            burst = self.timing.packet_span(cycle, self.fs)
            slack = min(allowance, round(.035*self.fs))
            # A measured short raster needs 35 ms receive slack; a long's
            # answer word needs no more room than stock leaves after it.
            reach = (slack if cycle == round(self.timing.cycle_s*self.fs)
                     else min(allowance, round(LONG_WORD_GUARD_S*self.fs)))
            if (burst_heard and proposal.stream_sample < onset+burst+slack
                    and proposal.stream_sample+length+reach > onset):
                return False
            if invited or once:
                return True
            following = onset + ((proposal.stream_sample-onset)//cycle+1)*cycle
            if proposal.stream_sample < following-cycle+burst+slack:
                return False
            return proposal.stream_sample + length + reach <= following

        # A short heard a slot or more after a checked long has ended that long's raster.
        stale = not live or heard is not None and (not long or heard[1] == round(self.timing.cycle_s*self.fs)
                                       and heard[0] >= phase.onset+phase.cycle//2)
        return ((heard is None or clears(heard[0], heard[1], True, *heard[2:]))
                and (stale or clears(phase.onset, phase.cycle, False)))

    def _staged_short_raster(self, view):
        # Rule 1, VE3KPG-40 12-18 05:33Z: a checked v55/A at 79.764 that
        # missed its publication deadline still ends the c1 chirp raster the
        # published view predicted at 79.771; that guess cannot veto 80.689.
        phase, heard = view.peer_phase, view.heard()
        queued = self._slot_backlog + self._slot_decision.observations
        onsets = [obs.stream_sample for reg, _ in queued
                  if (obs := reg.observation).kind == Kind.SHORT and obs.placed
                  and obs.header in ('A', 'B') and obs.value is not None and 0 <= obs.value < 64
                  and not (obs.provisional or obs.weak or obs.unexpected)
                  and reg.outcome in (Registered.NEW, Registered.CONFIRMED, Registered.ENRICHED)
                  and (phase is None or obs.stream_sample > phase.onset)
                  and (heard is None or obs.stream_sample > heard[0])]
        return (max(onsets), round(self.timing.cycle_s*self.fs)) if onsets else None

    def watch_acquisition(self, proposal):
        return (proposal is self._next
                and self.peer_phase is not None and self.peer_phase.generation == self._peer_generation
                and not proposal.payload and proposal.accepted_target is None
                and (proposal.kind == Kind.WORD and proposal.word == 'Y27'
                     or proposal.kind == Kind.BODY and proposal.status == 0x40)
                and proposal.state in (State.ISS_GRANT, State.IRS_BREAKIN)
                and (proposal.peer_watch_generation is None
                     or self.peer_watch is not None
                     and proposal.peer_watch_generation == self.peer_watch.generation))

    def _watch_qualifies(self, reg):
        watch, obs = self.peer_watch, reg.observation
        return (watch is not None and reg.peer_watch_generation == watch.generation
                and reg.outcome in (Registered.NEW, Registered.CONFIRMED, Registered.ENRICHED)
                and (obs.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP) and obs.frame is not None
                     or watch.cycle == round(self.timing.cycle_s*self.fs) and obs.kind == Kind.SHORT
                     and obs.placed and obs.header in ('A', 'B')
                     and obs.value is not None and 0 <= obs.value < 64)
                and not obs.weak and not obs.provisional and not obs.unexpected
                and obs.stream_sample >= watch.onset
                and abs(obs.stream_sample-watch.onset
                        - round((obs.stream_sample-watch.onset)/watch.cycle)*watch.cycle)
                <= round(.035*self.fs))

    def _recover_peer_turn(self, due=None):
        # Row 7's sender hold cannot own the peer's recovered turn.
        self.exhausted_hold = None
        self._counter_raster = None
        watch = self.peer_watch
        self.revoke_peer_watch()
        self.state = State.IRS_ANSWER
        if self._next is not None and self._next.accepted_target is None:
            self._next = None
        self._clear_ack_wait()
        self._handback_pending = None
        self._offer_at = None
        if watch is not None and watch.last_attempt is not None:
            self.next_offer_at = watch.last_attempt + round(HANDBACK_REOFFER_SECONDS*self.fs)
        if due is not None and self._next is None:
            self._next = self._held_proposal(due)

    def _handback_exit(self, at):
        self._clear_ack_wait()
        # Standing rule "never fix a stall by disconnecting": row 18
        # holds an empty turn; only application completion authorizes close.
        if not self.app_done:
            self.state = State.ISS_HOLD
            if self.last.state == State.ISS_HANDBACK:
                self.counter = self._empty_number()
            self._idle(at)
        else:
            self._requeue()
            self._body(at, 0x20, State.ISS_CLOSE)

    def waiting_status(self, onset):
        result = []
        if self._offer_at is not None:
            elapsed = max(0, min(4, (onset-self._offer_at)//round(self.timing.cycle_s*self.fs)))
            result.append(f'handback={elapsed}/4')
            if self.next_offer_at is not None:
                result.append(f'reoffer_in={max(0., (self.next_offer_at-onset)/self.fs):.3f}')
        elif (not self.managed_application and self.state == State.ISS_HOLD
              and not self._handback_attempted and self._hold_started is not None
              and self._hold_until is not None and onset < self._hold_until):
            elapsed = max(0, (onset-self._hold_started)//round(self.timing.cycle_s*self.fs))
            result.append(f'hold={min(self.hold_cycles, elapsed)}/{self.hold_cycles}')
        if self.managed_application:
            remaining = ('unarmed' if self.application_deadline is None else
                         f'{max(0., self.application_deadline-self._wall_clock()):.3f}')
            result.append(f'application_remaining={remaining}')
        return result

    def finish_application(self, now, failure=None, *, operator=False):
        if operator:
            if (self._slot_backlog or self._slot_decision is not None
                    and self.decision_view._peer_close_reply is None):
                # Replay checked evidence before deciding whether data is
                # still owed; a pre-request publication cannot erase QRT.
                self.cancel_slot()
            # Rows 48/51: the peer's close already owns its X27/V27
            # answer. Ctrl-G joins it, including an armed terminal answer.
            if (self.state == State.DOWN
                    or self.state == State.IRS_CLOSE and not self._closing_failure
                    or self.decision_view._peer_close_reply is not None):
                return
            if self.operator_close_requested is not None:
                return
            self._operator_end = True
            self.operator_close_requested = now
            self.operator_close_keyed = None
            self._close_taken = None
            self._close_refusals = 0
            self._close_held_v27 = False
            self.close_context = None
            self._close_candidates.clear()
            self.app_done = True
            if (self._refused_data_end > self.outbox.arq.tx_acked_bytes
                    or self._refused_offer is not None):
                # Rows 11/12: S1 93.350 and S2 82.470 resolve the refused
                # source in a lower form. VE3KPG 12-18 134.665 keeps Z27
                # over a 0x20 that bypassed it, and VE3KPG-40 15:47Z over
                # five that bypassed a refused empty offer. Retain the data
                # transaction; the operator's independent deadline still
                # starts now.
                self._close_pending = now
            else:
                self._start_close(now)
            return
        if failure:
            # Standing rule: N5TW 12-16 21:17Z's failed P1 teardown
            # is not FQ/FF, an operator close, or undecoded-cycle link loss.
            self.application_failure = self.reason = failure
            return
        self._grant_receive_origin = None
        if self.app_done and (failure is None or self._closing_failure):
            return
        self._cancel_credit('application finished')
        self._clear_opening_credit()
        self.revoke_peer_watch()
        self.app_done = True
        terminal = self._closing_failure or not self.outbox.inflight and not self._bytes_waiting()
        if (self.managed_application and terminal and not self._closing_failure
                and (self.state in ISS_TURN and self._blocked_redue
                     and self.last is not None and self._offers_turn(self.last)
                     or self.state == State.ISS_GRANT and self._refused_due is not None
                     and (self.pending or self._deferred is not None))):
            # Rows 22/43: WS8EOC-80 14:56Z's taking Y27 still owns its
            # body/grant slot; drained FQ cannot replace that answer with close.
            return
        if (self.managed_application and terminal and not self._closing_failure
                and self._owes_take()):
            # Rules 2/3: VE3KPG-40 12-19 22:46Z held W27 to our fill and
            # VE3KPG-80 12-18 05:42Z Z27 to our last body, then the same word
            # to a close keyed over them. The packet goes again until a
            # changed word takes it; the close follows, or keys anyway once
            # the peer has left it untaken for the close's own timeout.
            self._close_pending = now
            return
        # A successful IRS finish can be caused synchronously by accepted FQ.
        # Its pending/selected/deferred answer must retain its normal key turn.
        if (self.managed_application and terminal
                and (self._closing_failure or self.state in ISS_TURN)):
            # Tape carries the 0x40 body only in answer to a 0x4x packet
            # (S2 111.812, 118.983; k0003 1477.449). A failed client (WS8EOC
            # 12-09 24.42 s, body keyed on a 0x00 packet) keeps answering,
            # its owed answers with it, and asks when the peer offers
            # (K4MSU-40 12-12 19:35Z left the c0 at 27.26 unanswered).
            answering = (self.breakin == 'stock' and self.state == State.IRS_ANSWER
                         and not self._invited())
            self._clear_offer()
            if not answering:
                self._clear_ack_wait()
                self._cancel_deferred('application finished')
                self._accepted_proposal = None
                self.pending.clear()
                self._speculative.clear()
            if self.state in ISS_TURN:
                self._next = None
                self._requeue()
                self._body(self.next_raster(now), 0x20, State.ISS_CLOSE)
                self.state = State.ISS_CLOSE
            elif answering:
                pass
            elif self.state in (State.IRS_ANSWER, State.IRS_YIELD, State.IRS_BREAKIN):
                self._next = None
                self._break_in(self.next_raster(now))
                self.state = State.IRS_CLOSE
        elif self.managed_application and self.state in (State.ISS_HOLD, State.ISS_HANDBACK,
                                                        State.ISS_GRANT):
            self._next = None
            self._begin_data_turn(self.next_raster(now), word_yield=True)
        if (
            self.state == State.ISS_HOLD
            and not self.outbox.queued
            and not self.outbox.inflight
        ):
            self._hold_until = now
            if self._next is not None and self._next.state == State.ISS_HOLD:
                self._body(self._next.stream_sample, 0x20, State.ISS_CLOSE)

    def _start_close(self, now):
        receiving = self.state not in ISS_TURN and self.state != State.ISS_CLOSE
        due = self.breakin_due(now) if receiving else self.next_raster(now)
        reason = (self.application_failure or 'operator QRT'
                  if self.operator_close_requested is not None else 'application finished')
        self._close_pending = None
        self._refused_offer = None
        self._cancel_data_advance()
        self._cancel_credit(reason)
        self._clear_opening_credit()
        self.revoke_peer_watch()
        self._clear_ack_wait()
        self._cancel_deferred(reason)
        self._accepted_proposal = None
        self.pending.clear()
        self._speculative.clear()
        self._blocked_redue = False
        self._requeue()
        # Rows 47–49: a receiving closer uses its answer slot for
        # Y27 + 0x20 directly; an ordinary 0x40 request delays the close.
        self._body(due, 0x20, State.ISS_CLOSE)
        self.state = State.ISS_CLOSE
        if (head := self._request_heard()) is not None and self.close_context is not None:
            # Rows 22/47: VE3KPG-40 12-23 20:05Z's request at 119.616 was read
            # before the close it released, which keyed 121.191 for 120.541.
            self.close_context.head_at = head
            self._next = replace(self._next, stream_sample=self.next_raster(now))

    def _request_heard(self):
        """The onset of the Y27 + body the peer answered our last packet with."""
        for reg in reversed(self.events):
            obs = reg.observation
            if self.last is None or obs.stream_sample <= self.last.stream_sample:
                return None
            if (reg.responds_to == self.last.stream_sample
                    and reg.outcome not in (Registered.EXPIRED, Registered.CONTRADICTED)
                    and not obs.provisional and not obs.weak and not obs.unexpected):
                if obs.kind == Kind.BODY and obs.frame is not None:
                    return obs.stream_sample if obs.frame.status.protocol in (0, 2) else None
                if (obs.kind == Kind.WORD and obs.word == 'Y27'
                        and obs.extent_s is not None and obs.extent_s > .50):
                    return obs.stream_sample
        return None

    def close_for_identification(self, now):
        """Retire data at a packet boundary, retaining every selected reply."""
        # Standing rule "never fix a stall by disconnecting": an ID
        # deadline is not an operator close, mail end, or peer link loss.
        if self.app_done or self.close_context is not None:
            self._close_early(now, 'identification deadline')

    def cipher_failed(self, now):
        """The link's cipher has failed: close behind the packets that can still
        go. Row 47: a receiving closer's 0x20 takes its answer slot, whether or
        not it could read the peer's packet."""
        receiving = self.state.name.startswith('IRS')
        if self.operator_close_requested is None and (receiving or not self.app_done):
            self.finish_application(now, operator=receiving)

    def close_unsealed(self, now):
        """The link's cipher has failed and the packet that is due needs it:
        nothing more of ours can be sent, so the link closes without it."""
        self._next = None
        self._requeue()
        self.outbox.arq.clear_unsent()
        self._close_early(now, 'payload cipher failed')

    def _close_early(self, now, reason):
        if self.state in (State.DOWN, State.ISS_CLOSE, State.IRS_CLOSE):
            return
        self.revoke_peer_watch()
        if self._next is not None and self._next.peer_watch_generation is not None:
            self._next = replace(self._next, peer_watch_generation=None)
        self.app_done = self._closing_failure = True
        self.identification_closing = True
        self.reason = reason
        if (self.state not in ISS_TURN or self._accepted_proposal is not None
                or self._deferred is not None
                or any(s not in self._decided for s in self.pending)
                or self._next is not None and (self._next.kind == Kind.WORD
                                              or self._next.accepted_target is not None)):
            return
        due = self._next.stream_sample if self._next is not None else self.next_raster(now)
        self._cancel_credit(reason)
        self._clear_opening_credit()
        self._clear_ack_wait()
        self._requeue()
        self._body(due, 0x20, State.ISS_CLOSE)
        self.state = State.ISS_CLOSE

    def start(self, at):
        self._advance(at)

    def _short(self, at, index, *, repeat=False):
        if not repeat:
            self._rung_word = None
        self._next = Proposal(
            Kind.SHORT,
            at,
            value=self.ladder[index],
            header="B" if repeat else "A",
            state=State.ISS_LADDER,
            index=index,
            repeat=repeat,
        )

    def _next_number(self):
        """The number of the packet after our last, None when all four are out.

        0 opens a turn, and the turn counts on from there. A receiver drops a
        packet numbered like the last it took and takes any other, so the
        number is neither that one's nor one of those sent since, which it may
        have taken unheard. A peer that has sent a packet itself may count
        from the start of a turn, where a receiver drops 3."""
        last = self.last
        if (last is None or last.kind == Kind.WORD
                or self.state in (State.IRS_ANSWER, State.IRS_YIELD)
                or self._peer_sent() and (
                    self._peer_word is None or last.state == State.IRS_BREAKIN)):
            # The peer's own packet was its turn, and ours starts afresh:
            # WS8EOC-40 12-15 15:29Z took our c0 body behind a c0 request.
            return 0
        if last.kind == Kind.SHORT:
            if last.value < 8 or last.value == 38:
                return 0
        number = self._number_after(last)
        sent, taken = [], None
        for packet in reversed(self._emissions.values()):
            if packet.kind == Kind.WORD:
                break
            if packet.kind in DATA_KINDS:
                if self._number_taken_at is not None and packet.stream_sample <= self._number_taken_at:
                    taken = packet
                    break
                sent.append(packet)
        # A receiver counting from the start of a turn has 3 as its last.
        out = {3} if taken is None or self._peer_sent() else set()
        if taken is not None:
            out.add(taken.status & 3)
        # Z27 took nothing. The word held over a packet took nothing either,
        # unless an unanswered one before it changed the word unheard.
        answered = True
        for (_, status, _), copies in groupby(
                reversed(sent), key=lambda p: (p.kind, p.status, p.payload)):
            words = {self._answers[p.stream_sample] for p in copies
                     if p.stream_sample in self._answers}
            untaken = words and None not in words and (answered or 'Z27' in words)
            if not untaken:
                out.add(status & 3)
            answered = bool(words)
        return next((n for n in ((number + i) % 4 for i in range(4)) if n not in out), None)

    def _peer_sent(self):
        """The peer's own packet is the last thing heard since ours."""
        return self._peer_word in (None, 'Y27') and self._peer_word_at > self.last.stream_sample

    def _hold_number(self, at):
        """Key our last packet again: a word that changes on it frees a number."""
        self._next = replace(self.last, stream_sample=at, repeat=True,
                             header=self._repeat_header(self.last))

    def _empty_number(self):
        """An empty packet or offer the peer drops as a copy is answered, and
        that answer frees the next number."""
        number = self._next_number()
        return self._number_after(self.last) if number is None else number

    @staticmethod
    def _number_after(packet):
        return short_counter(packet.value) if packet.kind == Kind.SHORT else (packet.status + 1) % 4

    def _close_number(self):
        """A close cannot wait for a number. With all four out it goes under two
        in turn: the last packet taken has at most one of them."""
        last = self.last
        if last is not None and last.kind == Kind.BODY and last.state == State.ISS_CLOSE:
            return last.status & 3 ^ self._close_alternates
        self._close_opens_turn = (last is None or last.kind == Kind.WORD
                                  or last.state not in ISS_TURN)
        number = self._next_number()
        self._close_alternates = number is None
        return self._number_after(last) if number is None else number

    def _body(self, at, status, state, payload=b""):
        # VE3KPG-80 12-20 05:33Z held its granting V27 through eight 0x20
        # bodies numbered like the 0x40 one before them (243.0-258.9).
        if state == State.ISS_CLOSE:
            status |= self._close_number()
        elif state == State.ISS_HANDBACK:
            status |= self._empty_number()
        if state == State.ISS_CLOSE:
            self._grant_receive_origin = None
            self.revoke_peer_watch()
            self._clear_offer()
            if self.state != State.ISS_CLOSE:
                # A long and one more cycle: past that, nothing shows the peer is there.
                self._close_in_peer_turn = (
                    self.state not in ISS_TURN and self._peer_heard is not None
                    and at - self._peer_heard[0] <= 5*self.fs)
        if state == State.ISS_CLOSE and self.close_context is None:
            self._close_taken = None
            self.close_context = CloseContext(
                self.reason, self.app_done, bytes(self.outbox.arq._outbuf),
                self.outbox.inflight, at, self._wall_clock(),
                min(at + round(CLOSE_TIMEOUT_S * self.fs),
                    self.session_end or at + round(CLOSE_TIMEOUT_S * self.fs)),
                held_word_yield=self._held_word_yield)
            # Keep the admitted evidence in this one close context even if its
            # first proposal is refused. Its data episode may now release bytes.
            self._retire_data_episode()
        self._next = Proposal(
            Kind.BODY, at, payload=payload, status=status, state=state
        )

    def _idle(self, at, *, offer=False):
        status = self.counter | (0x40 if offer else 0)
        # Rows 18/23 / audit 4: empty normals share the per-form cap;
        # k0003 1488.061 supplies the offer, not an exhaustion count.
        self._next = Proposal(Kind.NORMAL, at, status=status, state=State.ISS_HOLD,
                              header=self._normal_header(status),
                              purpose='fill' if offer or self.breakin == 'stock' else None)

    def _idle_ack(self, reg):
        """Whether a word takes the idle packet on air: it answers our last
        key, or the copy before it when a slot keyed the packet again with
        that copy's answer unconfirmed."""
        word, at = reg.observation.word, reg.responds_to
        last, copy = self.last, self._emissions.get(at)
        return (last is not None and last.kind == Kind.NORMAL
                and (at == last.stream_sample or copy is not None and copy.kind == Kind.NORMAL
                     and copy.state == last.state and copy.status == last.status
                     and abs(last.stream_sample - at - round(self.timing.cycle_s * self.fs)) <= self.fs // 100)
                and self._advances(word) and word != 'U27' and at != self._acked_idle)

    @staticmethod
    def _opens_close(packet):
        return (packet.kind == Kind.BODY and packet.status & 0x60 == 0x20
                or packet.kind == Kind.SHORT and packet.value == 29)

    def _read_close_take(self, reg):
        """Row 48: X27 takes the close body, or the v29 behind a grant. Behind
        data of ours the taking word is the other plain one: V27 after X27. V27
        to a turn's first packet reads nothing (WS8EOC-40 12-19 00:18Z held it
        through eight). Like a data ACK, its first 20 symbols decide the next
        slot (k0003 1540.140 -> v37 at 1540.461)."""
        obs = reg.observation
        target = self._emissions.get(reg.responds_to)
        if (target is None or not self._opens_close(target)
                or obs.weak or obs.unexpected
                or reg.outcome in (Registered.EXPIRED, Registered.DUPLICATE)
                or not self._in_answer_slot(obs.stream_sample, target)):
            return
        if obs.word == 'X27' or (obs.word == 'V27' and not self._close_opens_turn
                                 and self._advances('V27')):
            self._close_taken = obs.word
        elif (reg.replaced is not None and reg.replaced.word == self._close_taken != obs.word
              and not obs.provisional):
            self._close_taken = None

    def _copy_of_last(self, packet):
        last = self.last
        return (packet is not None and last is not None
                and (packet.stream_sample == last.stream_sample
                     or last.repeat and packet.stream_sample < last.stream_sample
                     and (packet.kind, packet.status, packet.payload, packet.value)
                     == (last.kind, last.status, last.payload, last.value)))

    def _owes_take(self):
        """Rule 3: our last empty packet goes again until a changed word takes it."""
        last = self.last
        return (self.state in ISS_TURN and last is not None and last.kind != Kind.WORD
                and not last.payload and self._taken_at != last.stream_sample)

    def _took_number(self, packet):
        if packet.kind in DATA_KINDS and packet.stream_sample > (self._number_taken_at or -1):
            self._number_taken_at = packet.stream_sample
            self._answers.clear()

    def _idle_taken(self, reg, at):
        self._acked_idle = reg.responds_to
        self._took_number(self._emissions.get(reg.responds_to, self.last))
        # Inference for an empty T27 successor: a taking trial answer
        # resolves the trial even when there is no source loan to commit.
        self._trial_success = None
        self._hear(reg.observation.word)
        self._clear_ack_wait()
        if self._data_packet is not None and self._data_packet.purpose == 'fill':
            # Rule 3 / rows 1/23: taking an empty offer ends its copy
            # budget; queued source has spent no copies. The cap is our
            # own choice; no stock tape gives an exhaustion count.
            self._data_packet = None
            self.data_repeats = 0
        self.counter = (self.counter + 1) % 4
        self._first_data = self._word_yield = False
        if self.sends_data:
            self._data(at)
        else:
            self._idle(at)

    def _normal_header(self, status):
        """B for another copy of the normal we last keyed, as stock keys every
        copy after a packet's first; A opens a packet."""
        last = self.last
        return "B" if last is not None and last.kind == Kind.NORMAL and last.status == status else "A"

    def _fresh_forms(self):
        self.data_kind = self._payload_kind
        self.normal_level = 5
        # Row 26: a grant owes the ladder even when a prior chirp climbed
        # back to LONG with no ladder left (K4MSU-40 12-16 15:07Z).
        self.ladder = self._entry_ladder()
        # VE3KPG's next turn is in normal shorts again (S1 110.800).
        self.long_level = self._payload_level

    def _entry_ladder(self):
        loaded = (self.breakin == 'stock' and self._payload_ladder == LADDER_LONG
                  and self._bytes_waiting()
                  and len(self.outbox.inflight)+len(self.outbox.arq._outbuf) >= LOADED_BYTES)
        return LADDER_LOADED if loaded else self._payload_ladder

    def _begin_data_turn(self, at, state=State.ISS_DATA, *, word_yield=False,
                         counted_continuation=False, grant_word=None, offered_body=None):
        self._confirm_request_loan()
        self._counter_raster = None
        self._offer_unanswered = None
        self._fresh_forms()
        if self.peer_watch is not None or self.peer_phase is not None and self.peer_phase.kind in (Kind.LONG, Kind.CHIRP):
            self.revoke_peer_watch()
            self.peer_phase = None
            self._peer_consumed = None
        if self._closing_failure:
            self._requeue()
            self._body(at, 0x20, State.ISS_CLOSE)
            return
        if self._handback_offer_open:
            # Every route out of a hand-back offer, including a counted-idle
            # ACK or an empty checked BODY, must use the same mail gate.
            if not self._bytes_waiting():
                self.state = State.ISS_HOLD
                self._idle(at)
                return
            if counted_continuation and not self.ladder and self.data_kind != Kind.CHIRP:
                # Body mode continues the offer's counted cycle.
                self._handback_attempted = False
                if self.managed_application:
                    self._hold_until = None
                self._clear_offer()
                self._data(at)
                return
            word_yield = True
        # Bytes still out keep their number: the peer may have taken them.
        ours = (offered_body is None and self.state in ISS_TURN and self.last is not None
                and self.last.kind != Kind.WORD and self.last.state in ISS_TURN
                and not self.outbox.inflight)
        number = self._next_number()
        if ours and number is None:
            if self.last.kind != Kind.SHORT:
                self._hold_number(at)
                return
            number = short_counter(self.last.value)
        self._clear_held_word_yield()
        self._retire_data_episode()
        self._requeue()
        self._data_packet = None
        self._unread_body = None
        # H1 of K4MSU 05:05Z: the peer may count our bare Y27 as c0.
        self.counter = int(word_yield and self.y27_first_body == 'c1' and self.last is not None
                           and self.last.kind == Kind.WORD and self.last.word == 'Y27')
        self._first_data = True
        if ours:
            # The turn never left us, so its packets count on.
            self.counter, self._first_data = number, state == State.ISS_DATA_ACK
        self._callee_body = self._turn_moved = self._yielded = False
        self._grant_word = grant_word
        self._train_initial_data = not word_yield
        self._word_yield = word_yield
        self._ladder_returned = False
        self._chirp_origin = None
        if grant_word or not ours or self._peer_sent():
            self._heard, self._heard_at = grant_word, None
        # First-body T/W inference: with no received plain word in this
        # turn, retain V27 as the opening success word (opposite X refuses).
        self._plain_heard = grant_word if grant_word in ('X27', 'V27') else 'V27'
        self._trial_success = None
        self._last_chirp = None
        self._handback_attempted = False
        if self.managed_application:
            self._hold_until = None
        self._clear_offer()
        self._data_refusals.clear()
        self._clear_ack_wait()
        self._restart_packet = None
        self._announced = False
        self._awaiting_peer_turn = False
        if offered_body is not None:
            self._data_packet = offered_body
            if grant_word == 'V27' and not self._bytes_waiting():
                self._data_packet = None
                self._idle_turn(at, offered_body)
            elif grant_word == 'V27' and self._first_body_opens_ladder():
                self._turn_body = offered_body
                self._turn_values = self.ladder
                self._data_packet = None
                self.state = State.ISS_LADDER
                self._short(at, 0)
            else:
                self._data_packet = None
                self.data_kind = Kind.BODY
                self.ladder = ()
                self.counter = 1
                self._first_data = False
                self._data(at, kind=Kind.NORMAL)
        elif ours and state != State.ISS_DATA_ACK:
            if (self.ladder and self._bytes_waiting()
                    and self.counter == short_counter(self.ladder[0])):
                self._short(at, 0)
            else:
                self.data_kind = Kind.BODY
                self.ladder = ()
                self._data(at, state, Kind.NORMAL)
        elif word_yield and self.ladder and self.data_kind != Kind.LONG:
            self._short(at, 0)
        else:
            self._data(at, state, Kind.BODY)

    def _offers_turn(self, packet):
        return (packet.final and self.breakin == 'stock' and packet.kind in (Kind.LONG, Kind.CHIRP)
                and packet.status & 0x60 == 0x40)

    def _fill_long_class(self, at, kind, counter, level=None):
        # Row 23 policy, no stock tape: K4MSU-80 12-12 12:52Z 71.008
        # continued our offering long with fill on the established raster.
        status = counter | 0x40
        return Proposal(kind, at, status=status, state=State.ISS_DATA,
                        level=level, final=True, purpose='fill',
                        repeat=kind == Kind.CHIRP and self._last_chirp == (status, b''),
                        chirp_slot=self._chirp_slot(at) if kind == Kind.CHIRP else 0)

    def _idle_turn(self, at, body):
        """Holding the turn with nothing to send: the shorts of `idle_after`,
        to the 0x40 normal that offers it back (k0003 1483.060-1488.061)."""
        if (body.kind == Kind.BODY and body.status == 0x40 and not body.payload
                and self.app_done and not self.outbox.inflight and not self.outbox.queued):
            # Rule 8 / row 50: a drained closer's grant starts close, not
            # row 18's idle turn, and v29 opens it (S2 120.230, w0913
            # 523.086). VE3KPG held its granting V27 through eight 0x20 bodies
            # sent there instead (12-20 05:33Z 243.0-258.9).
            self._body(at, 0x20, State.ISS_CLOSE)
            self._next = Proposal(Kind.SHORT, at, value=29, state=State.ISS_CLOSE)
            return
        self._turn_body, self._turn_values = body, (idle_open(body),)
        self.index = 0
        self.state = State.ISS_LADDER
        self._short(at, self.index)

    def _hear(self, word):
        """`word` is the last heard, counted once for the packet it answers."""
        # Rule 3: a changed answer owes the ordinary turn decision.
        if self.exhausted_hold is not None and word != self.exhausted_hold.word:
            self.exhausted_hold = None
        if self._answering is None or self._heard_at != self._answering:
            self._heard_prior, self._heard_at = self._heard, self._answering
        self._heard = word
        if word in ('X27', 'V27'):
            self._plain_heard = word

    def _heard_before(self):
        """The last word heard before the answer to the packet this one answers."""
        answered = self._answering is not None and self._heard_at == self._answering
        return self._heard_prior if answered else self._heard

    def _advances(self, word):
        """A word different from the last one heard takes our packet, whichever
        word it is; the same word, or none, asks for it again (k0003 1526.161
        V27 then 1527.411 X27 to v13; S2 10.282, 11.532 to v60)."""
        return (word in p4words.STEPS
                and sender_reaction(self._heard_before(), word) in ADVANCES)

    def _data_ack(self, obs):
        # Rule 3 / flutter cells: a weak retired-copy word can suppress
        # credit for an unread successor, never establish that it was taken.
        # No stock tape covers this late-word recovery.
        return (self._data_packet is not None
                and obs.word not in self._data_uncertain_words
                and (self._data_reaction(obs.word) in ADVANCES and obs.word in p4words.STEPS
                     and (obs.word != 'U27'
                          or self._data_packet.kind == Kind.LONG and self.iss_u27 == 'ack')
                     or self._u27_takes_cut(obs.word)
                     or self._turn_body_v27(obs)))

    def _u27_takes_cut(self, word):
        """A changed U27 takes a chirp or long whose status carries neither
        more nor an offer: B1 22:42.247 0x12 drew U27 behind X27 and the
        sender went on to v6. A 0x61 chirp's U27 asks for it again (mon
        4008.223). The receiver keeps U27 on repeats (row 35b): K4MSU-80 12-19
        01:55Z held it to fourteen copies of a 0x00 chirp, and VE3KPG-40 12-19
        22:24Z to twelve copies of a 0x02 SL6 c2 from 144.665, through SL3,
        with no Z27, while we kept c2 and walked it to the chirp."""
        packet = self._data_packet
        return (word == 'U27' and packet.kind in (Kind.CHIRP, Kind.LONG)
                and not packet.status & 0x60 and self._data_reaction(word) == 'long')

    def _data_reaction(self, word):
        return sender_reaction(self._heard_before(), word, self._trial_success)

    def _data_refused(self, word, responds_to):
        return (self._data_reaction(word) == 'reform' and not self._z27_holds_form(word, responds_to)
                or self._held_u27_lowers(word, responds_to)
                or word == 'W27' and self._data_packet is not None
                and self._data_packet.kind == Kind.NORMAL and self._data_packet.level == 6)

    def _z27_holds_form(self, word, responds_to):
        """Whether Z27 keys a data long again in its form.

        A Z27 behind another word lowers the long at once: S2 78.712 X27, Z27
        -> 82.470 SF16. The first copy of the lower form is then keyed again
        under the same Z27, and its repeat lowers it: SL7, 6, 6, 5, 5. VE3KPG-40
        12-20 04:05Z answered an SL6 first copy Z27 at 245.9, its repeat Z27,
        and took the SL5 behind it; 14 of 15 such repeats from 12-19 05:08Z on
        drew Z27 again. Lowering on every Z27 runs a form below the receiver:
        K4MSU-80 12-19 01:55Z 319.381-360.631 went SL6 to chirp that way.

        A Z27 read whole only after the repeat is on the air answers the copy
        before it, and the repeat is still owed its own answer: WS8EOC-80
        12-19 05:08Z 514.381-521.549 took the SL2 repeat with X27."""
        packet = self._data_packet
        return (word == 'Z27' and packet is not None and packet.kind == Kind.LONG
                and bool(packet.payload) and responds_to == packet.stream_sample
                and (self._cut_word == 'Z27' or self.last.stream_sample > responds_to))

    def _held_u27_lowers(self, word, responds_to):
        """U27 held since the announcing short says the long is still unread.
        Gateways key it once more and then lower the form at its counter:
        VE3KPG-40 12-20 04:37Z 46.0 SL3 c2 twice, then SL2 c2."""
        packet = self._data_packet
        return (word == 'U27' and packet is not None and packet.kind == Kind.LONG
                and bool(packet.payload) and responds_to != packet.stream_sample
                and self._data_reaction(word) == 'repeat')

    def _offer_taken(self, obs):
        packet = self._data_packet
        return (obs.word == 'Y27' and self.breakin == 'stock' and packet is not None
                and packet.kind != Kind.WORD and packet.status & 0x60 == 0x40)

    def _request_takes(self, obs):
        # k0003 1535.188: a second Y27 to an ungranted counter takes nothing.
        packet = self._data_packet
        return (self.breakin == 'stock' and packet is not None and packet.kind in DATA_KINDS
                and packet.state != State.IRS_BREAKIN and packet.purpose != 'counter-body'
                and (obs.word == 'Y27' or obs.kind == Kind.BODY and obs.frame is not None))

    def _turn_body_v27_open(self):
        return (self._first_data and bool(self.ladder) and self._data_packet is not None
                and self._data_packet.kind == Kind.BODY
                and not self._data_packet.status & 0x20)

    def _turn_body_v27(self, obs):
        """V27 to our first body grants the turn whatever word stood before
        it: v13 follows and the body's bytes go again from the first (k0003
        1461.861, 1474.634, 1489.910). VE3KPG-40 12-15 15:43Z answered nine
        copies of one body V27 behind V27."""
        return obs.word == 'V27' and not obs.weak and self._turn_body_v27_open()

    def _handback_seed(self, reg, now):
        obs = reg.observation
        if (not self._bare_word(obs) or obs.word not in ('V27', 'X27', 'Z27')
                or obs.weak or obs.unexpected
                or reg.outcome in (Registered.EXPIRED, Registered.DUPLICATE)
                or self.last is None):
            return False
        if self.state == State.ISS_HANDBACK:
            if (self.last.state != State.ISS_HANDBACK
                    or reg.responds_to != self.last.stream_sample
                    or self._in_run_cadence(obs)):
                return False
            if obs.word == 'Z27':
                if obs.provisional:
                    self._wait_for_ack(obs)
                else:
                    self._clear_ack_wait()
                    self._handback_refusals.add(reg.responds_to)
                    if len(self._handback_refusals) >= 2:
                        self._handback_exit(self.next_raster(now))
                        if not self.managed_application or self.app_done:
                            self.reason = 'handback refused twice by Z27'
                return True
            if obs.provisional:
                self._wait_for_ack(obs)
                if obs.word == 'V27':
                    # Reserve the imminent raster before the word's tail resolves.
                    self._handback_pending = (obs.stream_sample, self.last, self.repeats)
                    self._seeded(self.next_raster(now), self.last)
                return True
            self._clear_ack_wait()
            if obs.word == 'X27':
                self._accept_handback(self.next_raster(now))
                event = 'handback-accepted'
            else:
                self._seeded(self.next_raster(now), self.last)
                event = 'handback-seed'
            self.link_events.append(dict(event=event, at=obs.stream_sample))
            return True
        if (self.breakin == 'stock' or obs.word != 'V27' or obs.provisional or not self.sends_data
                or self._handback_attempted or self.app_done
                or self._bytes_waiting() or self._data_packet is not None
                and self._data_packet.purpose != 'fill'):
            return False
        if self.state == State.IRS_ANSWER and self.last.kind == Kind.WORD:
            if self.last.state != State.IRS_ANSWER or self.last.word == 'Y27':
                return False
            # A peer that sent us data this turn and then keyed shorts is still
            # mid-transfer: VE3KPG 11-21 (v60/B, V27 35.366), WS8EOC 11-14
            # 05:36Z (v56, 39.111) and K4MSU 15:45Z (v52, 39.106) each keyed a
            # lone V27 after our answer, halfway through the greeting.
            if self.acked_counter is not None and self.last.peer_control is not None:
                return False
            if not self._in_answer_slot(obs.stream_sample, self.last, repeated=True):
                return False
        elif self.state == State.ISS_HOLD and self.last.kind == Kind.NORMAL:
            if (reg.responds_to != self.last.stream_sample
                    or self._advances(obs.word)):
                return False
        else:
            return False
        at = self.next_raster(now)
        self._clear_ack_wait()
        # Row 23 / audit 4: tracking an empty cut adds no source loan
        # to the legacy handback seed; its new exchange owns the copy count.
        self._data_packet = None
        self.data_repeats = 0
        self._body(at, 0x40, State.ISS_HANDBACK)
        self._hold_until = at + round(4*self.timing.cycle_s*self.fs)
        return True

    def _seeded(self, at, body):
        """The slot after V27 answers our hand-back body.

        Every stock new ISS in k0003 (1460.934, 1473.708, 1481.812, 1488.988,
        1524.906) keyed a robust-short ladder after its first body, never a
        normal: 13 -> 60/61 before the SL3 long, 13 -> 12 -> 11 -> 10 before an
        SL5 short."""
        if self.turn_entry != 'ladder':
            self.counter = self._empty_number()
            self._idle(at)
            return
        self._turn_body = body
        self._turn_values = (self._payload_ladder if self._payload_ladder and self._bytes_waiting()
                             else (idle_open(body),))
        self.index = 0
        self.state = State.ISS_LADDER
        self._short(at, 0)

    @property
    def ladder(self):
        if self._turn_body is not None and self.state == State.ISS_LADDER:
            return self._turn_values
        return self._ladder

    @ladder.setter
    def ladder(self, values):
        self._ladder = values

    def idling(self):
        """On the shorts of a turn with nothing to send."""
        return (self.state == State.ISS_LADDER and self._turn_body is not None
                and self._ladder_recut is None and max(self.ladder) <= 15 and min(self.ladder) >= 8)

    def _idle_step(self, word):
        """Put behind the idle short that `word` takes the one that follows it."""
        run = self.ladder[:self.index+1]
        value = run[-1]
        # No gateway announced behind T27 to v12-v15. v8-v11 comes first.
        if self._bytes_waiting() and not (word == 'T27' and value >= 12):
            if self._payload_kind == Kind.CHIRP:
                self._fresh_forms()
            follows = idle_announce(value, word, self._payload_kind)
        else:
            if word == 'T27' and value >= 12:
                self._idle_plain = self._plain_heard
            follows = idle_after(value, word, trial=(
                len(run) > 1 and value < 12 <= run[-2] and word != self._idle_plain))
        self._turn_values = run if follows is None else (*run, follows)

    def _idle_over(self, *, silent=False):
        if not self.app_done or self._bytes_waiting():
            return False
        if not silent:
            return not self.managed_application
        # A held word can repeat the same short without a silent slot.
        return (self.operator_close_requested is None
                and not self.outbox.queued and not self.outbox.held
                and not self.outbox.arq.payload_ledger.pending
                and (self._peer_heard is None or self._peer_heard[1])
                and not self._read_unacknowledged()
                and self._deferred is None and self._accepted_proposal is None
                and all(s in self._decided for s in self.pending)
                and (self._peer_emission_at is None or all(
                    at > self._peer_emission_at for at in islice(reversed(self._emissions), SHORT_COPIES))))

    def idle_shorts(self):
        """The shorts that can follow the one on the air, for the waveform cache."""
        if not self.idling():
            return ()
        value = self.ladder[self.index]
        follows = {idle_after(value, 'X27'), idle_after(value, 'T27'), idle_after(value, 'W27'),
                   idle_after(value, 'X27', trial=True),
                   idle_announce(value, 'X27', self._payload_kind),
                   idle_announce(value, 'W27', self._payload_kind)}
        return tuple(follows - {None})

    def _after_turn_ladder(self, at):
        values = self.ladder
        recut = self._ladder_recut
        self._ladder_recut = None
        if recut is not None and self._turn_body is recut:
            # S1 92.100 -> 95.849: the refused normal's source follows
            # v8/c2, v59/c3 as protocol-0 SF8/c3, including queued bytes.
            # The announcing short supplies the counter, unlike a long recut.
            self._turn_body, self.index = None, 0
            self.counter = short_counter(values[-1])
            self._first_data = self._word_yield = False
            # The announcing pair's own answers replace a plain-word trial.
            self._trial_success = None
            self._chirp_origin = None
            self._announced = self.data_kind == Kind.LONG
            if not recut.payload:
                # An empty refused cut owns no loan, even if source arrived
                # during the ladder. Do not transfer a zero-capacity prefix.
                self._next = self._fill_long_class(at, self.data_kind, self.counter,
                    self.long_level if self.data_kind == Kind.LONG else None)
                self._next = replace(self._next, status=recut.status & ~3 | self.counter,
                                     final=recut.status & 0x60 == 0x40)
                return
            self._data(at)
            status = recut_status(recut, self._next.payload) & ~3 | self.counter
            if self.outbox.queued and status & 0x60 == 0x40:
                status &= ~0x40
            self._next = replace(self._next, status=status, final=status & 0x60 == 0x40)
            return
        self._unread_body = None
        self._turn_body, self.index = None, 0
        # The packet after the ladder carries its last short's counter: long
        # c2 after 13, 60 (k0003 1477.461, 1529.906), long c1 after 61
        # (1491.503), normal c0 after 13, 12, 11, 10 (1488.060).
        self.counter = short_counter(values[-1])
        form = announced(values[-1])
        if len(values) > 1 and values[-2] <= 15 and form in (3, 4) and values != self._ladder:
            self._take_form(form)
        # After v10 comes the normal short (k0003 1488.061, S2 5.610), never
        # a long no short announced.
        # A long or chirp a short did announce goes empty: VE3KPG-80 12-20
        # 06:03Z took v53 with U27 at 103.415 and answered none of the empty
        # normals keyed from 103.740.
        idle = form is None and 8 <= values[0] <= 15
        if idle and self._payload_kind in (Kind.BODY, Kind.NORMAL) and self._turn_data_ready():
            self.data_kind = self._payload_kind
        elif idle or not self._bytes_waiting() and (form is None or self.app_done):
            self.state = State.ISS_HOLD
            self._hold_until = None
            self._offering = self.breakin == 'stock'
            # Rows 18/26, k0003 1488.061; KB5LZK 12-17 55.676:
            # an empty recovered turn offers a normal, including after descent.
            self._idle(at, offer=True)
            return
        self._handback_attempted = False
        if self.managed_application:
            self._hold_until = None
        self._clear_offer()
        self._first_data = self._word_yield = False
        self._after_ladder(at)

    def _handed_back(self):
        """Our idle turn ended in the 0x40 normal short that offers the turn
        back (k0003 1488.061), and the other station has not yet taken it."""
        self._offering = self._offering and self.state == State.ISS_HOLD
        return self._offering

    def _accept_handback(self, at):
        """Continue a confirmed X27 through the common hand-back mail gate."""
        self.counter = self._empty_number()
        self._first_data = self._word_yield = False
        self._begin_data_turn(at, counted_continuation=True, grant_word='X27')

    def _shorts_follow(self, word, state=None):
        """V27 to our first body opens the ladder: its bytes go again, from
        the turn's first byte, in the packet the ladder announces (k0003 keys
        `FS YY` in the body at 1473.710, v13 behind the V27 and the same bytes
        in the c2 long at 1477.460; w0913 493.456, k0054a 137.036). Changed
        X27/W27 takes the body, and the next bytes follow at the next counter
        in a normal short (k0003 1456.911 -> 1458.161 c1; S1 109.549 -> 110.800; B1
        22:51.217; W 59:52.177 -> 59:53.427). `state` is the body's own when
        its answer is confirmed after the ladder's first short has keyed."""
        packet, state = self._data_packet, state or self.state
        return (packet is not None and packet.kind == Kind.BODY and self._first_data
                and not packet.final and bool(self._ladder) and self.sends_data
                and not self._closing_failure and word not in ('X27', 'T27', 'W27')
                and (self.data_kind == Kind.LONG or state == State.ISS_DATA_ACK))

    def _resend_after_ladder(self, word):
        body = self._data_packet
        # Row 14: V27 grants the counter-answer sender but leaves its bytes
        # for replay: k0003 1473.710 FS YY -> V27 1474.634 -> v13/v60
        # -> c2 long 1477.460 with the same prefix (also 1461.861).
        self._commit_data(word, resend=True)
        if self._ladder in (LADDER_LONG, LADDER_LOADED):
            self._ladder = self._entry_ladder()
        self._turn_body, self._turn_values = body, self._ladder

    def _commit_data(self, word=None, *, resend=False, advance_counter=True):
        self._cut_word = None
        previous = self._heard_before()
        # T27 to a turn's first body starts a trial that V27 takes, whatever
        # word ended our turn before: 28 holds from 12-12 to 12-20.
        first = (self._first_data and self._data_packet is not None
                 and self._data_packet.kind == Kind.BODY)
        self._trial_success = ((previous if previous in ('X27', 'V27') and not first
                                else self._plain_heard)
                               if not resend and word == 'T27'
                               and previous != word else None)
        # Rows 1/10/13/33, rule 3: VE3KPG 12-17 14:46:09Z and
        # 15:39:29Z's keyed empty successor cannot change the W27 BODY's
        # normal continuation. T27 retains the higher form selected below.
        normal_after = (self._first_data and self._data_packet is not None
                        and self._data_packet.kind == Kind.BODY and not resend
                        and word in ('W27', 'X27'))
        # Rule 3: committed bytes no longer belong to an untaken-packet hold.
        self.exhausted_hold = None
        self._data_uncertain_words.clear()
        self._gateway_raster = None
        self._gateway_listen = None
        self._gateway_first_data = False
        self._clear_held_word_yield()
        self._retire_data_episode()
        self._train_active = False
        self._train_initial_data = False
        self._train_heads.clear()
        self.weak_ack = None
        if word is not None:
            self._hear(word)
        packet = self._data_packet
        if (word == 'T27' and not resend and packet is not None
                and packet.kind in (Kind.BODY, Kind.NORMAL)):
            kind, level = self.normal_short_after_t27(packet)
            if kind == Kind.NORMAL:
                self.data_kind, self.normal_level = kind, level
            else:
                self._take_form(level)
            if packet.kind == Kind.BODY:
                # Rule 4: a taken body continues in the stepped form; row
                # 14's prefix-replay ladder answers V27.
                self.ladder = ()
            else:
                self.link_events.append(dict(event='row17-policy', at=packet.stream_sample,
                    policy=self.after_t27_normal_short, probe=self.probe_t27_normal_short,
                    form=kind, level=level, counter=(packet.status + 1) % 4))
        elif (word == 'T27' and not resend and packet is not None
                and self.step_up(packet) is not None):
            self._take_form(self.step_up(packet))
        elif word == 'W27' and not resend and packet is not None and packet.kind == Kind.LONG:
            # Row 10 / rule 4: S2 37.460 -> 41.220 takes the long and
            # sends the next bytes one form down, at counter +1.
            # Other W27 form transitions have no stock sender tape.
            self._take_form(STEP_DOWN[packet.level])
        if resend:
            self._requeue()
        else:
            self._turn_moved = self._turn_moved or bool(packet is not None and packet.payload)
            if packet is not None:
                self._took_number(packet)
            if self.outbox.inflight:
                self._confirm_request_loan()
                self.outbox.commit()
            if packet is not None and packet.payload:
                self._body_cut = 0
                keyed = self._keyed_since_body()
                if (keyed and keyed[0].stream_sample < packet.stream_sample
                        and self.adapter.settle()):
                    self._receipt = self._body_long_receipt = None
        self._handback_attempted = False
        self._first_data = False
        self._word_yield = False
        self._announced = False
        if advance_counter:
            self.counter = (self.counter + 1) % 4
        self._data_packet = None
        if normal_after:
            self.data_kind = Kind.BODY
            # Row 13's X27-to-first-body continuation is SL5, independent
            # of a preceding turn's untaped row-17 level policy.
            self.normal_level = 5
            self.ladder = ()
        self.data_repeats = 0
        self._data_refusals.clear()

    def _keyed_since_body(self):
        """What we keyed behind the last copy of the peer's BODY, if our first
        word to it took it.

        V27 grants the turn and leaves the BODY's bytes owed (row 14), and a
        station that read nothing keys it too (row 34), so a sender may send
        them again. Our key alone settles nothing either: VE3KPG-80 12-20
        15:43Z repeats its FS Y body behind our v48."""
        if self._body_read_at is None:
            return ()
        keyed = [p for p in self._emissions.values() if p.stream_sample > self._body_read_at]
        word = next((p for p in keyed if p.kind == Kind.WORD), None)
        return (keyed[keyed.index(word):] if word is not None
                and word.word in ('X27', 'T27', 'W27') else ())

    def _peer_moved_on(self, obs):
        """The peer heard us take its BODY, or may have: equal bytes are new.

        Row 13: the next counted packet behind X27 carries the next bytes. A
        sender that missed the word keys its BODY or its request again. When
        neither was read before we asked for the turn, a BODY is delivered:
        repeated bytes can be seen, and lost ones cannot. A word taking a
        packet of ours shows it became the receiver, and its next turn counts
        from 0 again; a Y27 does not (VE3KPG-80 12-20 15:43Z). A turn that ends
        in the shorts behind a BODY still owes the BODY: WS8EOC-80 12-11
        06:02Z sends its greeting at 12.261 and again at 67.862."""
        keyed = self._keyed_since_body()
        if not keyed:
            return False
        if (obs.kind == Kind.BODY and self._received_at is not None
                and self._received_at > keyed[0].stream_sample and not self._body_in_ladder):
            return bool(source_payload(obs.frame.status, obs.frame.data))
        if obs.kind == Kind.NORMAL:
            return (self._read_after_body is None and not self.adapter.behind_shorts
                    and all(p.word != 'V27' for p in keyed))
        if (obs.kind == Kind.LONG and self.adapter.behind_shorts and keyed[0].word == 'X27'
                and self._body_long_receipt is not None and obs.frame.status.protocol == 2):
            # A final long has room for the whole BODY. A shorter field
            # after the normal's announcing shorts cannot be its restart.
            status, field = self._body_long_receipt.identity
            return (0 < len(source_payload(obs.frame.status, obs.frame.data))
                    < len(source_payload(Status.from_byte(status), field)))
        asked = next((p for p in keyed if p.kind == Kind.BODY and p.state == State.IRS_BREAKIN
                      or p.word == 'Y27'), None)
        return (obs.kind == Kind.BODY and asked is not None
                and bool(source_payload(obs.frame.status, obs.frame.data))
                and (self._read_after_body is None
                     or self._read_after_body > asked.stream_sample))

    def _data(self, at, state=State.ISS_DATA, kind=None):
        if self._handback_offer_open:
            self._begin_data_turn(at, state, counted_continuation=True)
            return
        kind = kind or (Kind.NORMAL if self.data_kind == Kind.BODY and not self._first_data
                        else self.data_kind)
        if self._closing_failure:
            self._requeue()
            self._body(at, 0x20, State.ISS_CLOSE)
            return
        level = (self.long_level if kind == Kind.LONG else
                 self.normal_level if kind == Kind.NORMAL and self.normal_level > 5 else None)
        size = (LONG_BYTES[level] if kind == Kind.LONG else SHORT_BYTES[level or 5]
                if kind == Kind.NORMAL else {Kind.CHIRP: 22, Kind.BODY: 31}[kind])
        if kind == Kind.BODY and self._body_cut:
            # An untaken BODY keeps its cut whatever queues behind it: none of
            # 360 repeated gateway bodies grew.
            size = self._body_cut
        payload = self.outbox.transfer(size)
        if kind == Kind.CHIRP and self._chirp_origin is None:
            self._chirp_origin = at
        if not payload:
            if self.app_done:
                self._body(at, 0x20, State.ISS_CLOSE)
            elif (kind in (Kind.LONG, Kind.CHIRP) and not self._first_data
                  and self.state != State.ISS_HOLD):
                # Rule 6 / row 23: an empty long-class cut offers in the
                # same form; a normal short would abandon the peer's raster.
                self._next = self._fill_long_class(at, kind, self.counter, level)
            else:
                # Row 18 (k0003 1483.060): an empty first cut holds on the
                # short raster; the configured long-class form has not aired.
                self.state = State.ISS_HOLD
                if self._hold_until is None:
                    self._hold_until = at + round(self.hold_cycles * self.timing.cycle_s * self.fs)
                    self._hold_started = at
                # A data body sets no offer bit; the fill normal after it marks
                # the turn's end, as the gateways' fill did (turn table row 23).
                self._idle(at, offer=self.breakin == 'stock')
            return
        # Rule 6: k0047's final chirps carry 0x42 and IDLE padding, just as
        # k0003's final robust long carries 0x43 and S2's carries 0x41.
        # A closing sender's last chirp goes without it: the 0x20 close follows (rule 8).
        final = not self.outbox.queued and (kind == Kind.LONG
                                          or kind == Kind.CHIRP and not self.app_done
                                          or self.breakin == 'stock' and kind == Kind.NORMAL)
        status = self.counter | (0x60 if kind == Kind.CHIRP and not final else
                                0x40 if final or self._first_data and self._word_yield else 0)
        if kind == Kind.LONG:
            status = self.long_status(self.counter, self.outbox.queued)
        elif kind == Kind.BODY and self.data_kind == Kind.LONG:
            status = self.counter
        self._next = Proposal(kind, at, payload=payload, status=status, state=state,
                              level=level, final=final,
                              header=self._normal_header(status) if kind == Kind.NORMAL else "A",
                              repeat=kind == Kind.CHIRP and self._last_chirp == (status, payload),
                              chirp_slot=self._chirp_slot(at) if kind == Kind.CHIRP else 0)

    def _chirp_slot(self, at):
        if self._chirp_origin is None:
            return 0
        return round((at - self._chirp_origin) / (self.timing.period(Kind.CHIRP) * self.fs))

    def _advance(self, at):
        if self._closing_failure:
            self._requeue()
            self._body(at, 0x20, State.ISS_CLOSE)
        elif not self.sends_data and self.app_done and not self.outbox.inflight:
            # Rule 8 / row 50: a drained closer's grant starts close, as it
            # does with data on (`_data`, `_idle_turn`); an idle hold here
            # keyed once and then owned every slot without a key.
            self._body(at, 0x20, State.ISS_CLOSE)
        elif not self.sends_data:
            self.state = State.ISS_HOLD
            self._idle(at)
        elif self.ladder:
            self._short(at, 0)
        else:
            self._data(at)

    def _after_ladder(self, at):
        self._announced = (self.last is not None and self.last.kind == Kind.SHORT
                           and announced(self.last.value) not in (None, Kind.CHIRP))
        if self.data_kind == Kind.LONG:
            if self._restart_packet is not None:
                packet, self._restart_packet = self._restart_packet, None
                self.outbox.transfer(len(packet.payload))
                self._next = replace(packet, stream_sample=at, repeat=True)
                return
        if self.data_kind == Kind.CHIRP:
            # A failed c0 still precedes the negotiated c1; its loan is not committed.
            if self._first_data and not self._word_yield:
                self.counter = (self.counter + 1) % 4
                self._first_data = False
            self._requeue()
            self._data_packet = None
            self._chirp_origin = None
        self._data(at)

    def long_status(self, counter, more):
        return counter | (0x60 if more and self.spug_policy == 'queued' else 0 if more else 0x40)

    def stepping_down(self):
        """What a refusal or silence could key in the next slot, for the
        waveform cache: the shorts, and (form, counter) of a long or chirp
        keyed with no short before it."""
        packet = self._data_packet
        # FAILDOWN / audit 5: the keyed successor owns its lower-form cache.
        if self._data_ahead is not None and self._data_ahead.expired:
            packet = self._data_ahead.keyed or packet
        if self.state in (State.ISS_DATA, State.ISS_DATA_ACK, State.ISS_HOLD) and packet is not None \
                and packet.kind in (Kind.BODY, Kind.NORMAL, Kind.LONG):
            if packet.kind == Kind.BODY:
                # Row 16, B1 22:36.617: v53 precedes the retained prefix.
                return (announcing(Kind.CHIRP, (packet.status + 1) % 4),), None
            form, below, shorts = packet_below(packet)
            return shorts, (below, packet.status & 3) if form is not None else None
        if (self.state == State.ISS_LADDER and not self._opening
                and self.last is not None
                and self.last.kind == Kind.SHORT and announced(self.last.value) != Kind.CHIRP):
            if self._unanswered_normal():
                return (self.ladder[1],), None
            return (rung_below(self.last.value)[1],), None
        return (), None

    def _leave_ladder(self, at):
        if self._turn_body is not None:
            self._after_turn_ladder(at)
        else:
            self._train_active = False
            self._after_ladder(at)

    _LADDER_EXIT = (
        'state', 'index', 'repeats', 'counter', '_turn_body', '_turn_values', '_hold_until',
        '_hold_started', '_offering', '_offer_at', 'next_offer_at', '_handback_pending',
        '_handback_attempted', '_first_data', '_word_yield', '_restart_packet',
        '_heard', '_heard_prior', '_heard_at', '_data_packet', '_chirp_origin', '_train_active',
        '_announced', '_ladder_recut')

    def _announcer_taken_plain(self, word=None):
        """An announcing last rung taken by a word other than U27.

        Every long or chirp on tape follows a U27 to its announcing short
        (rows 4, 14, 16; 20/20). A changed plain word takes the short itself
        (row 1), so the form it names does not follow. A copy of the rung
        already taken with U27 still calls for that form (row 37, WS8EOC-80
        12-12 02:38Z v53/B)."""
        word = word or self._rung_word
        return (word is not None and announced(self.last.value) is not None
                and 'U27' not in (word, self._rung_word))

    def _announce_again(self, at):
        """Row 1 on an announcing rung: the next short is the same announcer
        at the next counter, header A. KB2PCN-8 12-19 14:50Z answered v59/B
        X27, and VE3KPG-40 15:39Z answered v59/B X27 at 62.214; each refused
        with Z27 every copy of the long keyed behind it, at c3 and at c0.
        Z27, the same word or nothing keys the rung again (rows 2, 5)."""
        value = self.last.value
        short = announcing(announced(value), (short_counter(value) + 1) % 4)
        self._turn_body, self._turn_values = self._turn_body or self.last, (short,)
        self.index = 0
        self._short(at, 0)

    def _take_rung(self, at, word=None):
        if self._announcer_taken_plain(word):
            self._announce_again(at)
        else:
            self._leave_ladder(at)

    def _leave_rung(self, at):
        """The form a rung announces keys one slot behind it. When that slot
        has gone by unkeyed the rung goes again on B, and the form follows
        the answer to that copy. No tape shows a sender that
        announced a long and did not key it; keyed a slot late, the long sits
        off the raster its receiver keeps for it (WS8EOC-80 12-12 02:38Z:
        chirps from 129.436, its U27s at 128.186 + 3.425 + 3.75 n)."""
        if (at > self._own_slot() and announced(self.last.value) is not None
                and not self._announcer_taken_plain()):
            self._late_rung_exit = self.last.stream_sample
            self._short(at, self.index, repeat=True)
        else:
            self._take_rung(at)

    def _leave_on_provisional(self, obs, at):
        """Key the packet behind the last rung on the word's provisional read.

        The word ends 73-82 ms before the packet it admits (k0003 1477.137,
        1477.460; 1487.737, 1488.061), so its whole read can land after the
        slot is decided. A whole read that disagrees before the key puts the
        ladder back; after the key the packet stands and repeats on its
        raster like any other. A chirp is prepared with its rung and goes the
        same way: waiting for the whole word left its slot empty (WS8EOC-80
        12-12 02:38Z, U27 to v53/B confirmed 20 ms after the decision)."""
        if (obs.weak or self._closing_failure
                or self._turn_body is None and (self._handback_offer_open
                                                or not self._bytes_waiting())):
            return False
        held = {name: getattr(self, name) for name in self._LADDER_EXIT}
        self._ladder_exit = (obs.stream_sample, obs.word, held)
        if obs.word == 'U27':
            # The admitted packet can hear this grant again even if the
            # whole read never arrives. A withdrawn exit restores history.
            self._hear(obs.word)
        self._take_rung(at, obs.word)
        return True

    def _settle_ladder_exit(self, reg):
        """A later read of the word a ladder exit stands on."""
        obs = reg.observation
        sample, word, held = self._ladder_exit
        replaces = reg.replaced is not None and reg.replaced.stream_sample == sample
        if held is None:
            if replaces and not obs.provisional:
                self._ladder_exit = None
                if obs.word != word or reg.outcome == Registered.EXPIRED:
                    self.link_events.append(dict(event='ladder-exit-unconfirmed',
                                                 at=obs.stream_sample, word=obs.word, read=word))
            return
        target = self._emissions.get(reg.responds_to)
        if (replaces or self._next is None
                or obs.kind == Kind.WORD and target is not None and target.kind == Kind.SHORT):
            self._restore_ladder()

    def _restore_ladder(self):
        held = self._ladder_exit[2]
        self._ladder_exit = None
        if held is not None:
            for name, value in held.items():
                setattr(self, name, value)
            self._requeue()
            self._next = None

    def _key_ahead(self, obs, at, responds_to):
        """Key the run's next packet on the provisional read of its ack.

        The word to a long ends 81 ms before the next long (k0003 1468.111,
        1468.437) and the word to a normal short 80 ms before the next (S1
        111.730, 112.050). Nothing is committed until the whole word is read:
        one that disagrees leaves the unacknowledged packet in hand, and it
        goes again on our raster."""
        packet = self._data_packet
        long = packet.kind == Kind.LONG
        if self._data_refused(obs.word, responds_to):
            if packet.kind == Kind.NORMAL and not self._closing_failure:
                # S1 row 12 needs its first control in the next short slot.
                # VE3KPG 02:55Z's whole Z arrived after the prearmed cap
                # had keyed an unannounced long. A provisional refusal
                # prepares the control without taking or requeueing source.
                return self._step_down(at, refused=obs.word == 'Z27', defer=True)
            # Row 11 / rule 3, WS8EOC-80 05:24Z: the refusal owns the
            # next slot too. No stock tape covers provisional lowering;
            # retain the old loan until the whole word agrees. S2 74.632's
            # trial rejection uses this same recut, without byte credit.
            if not long or self._closing_failure:
                return False
            _, below, _ = packet_below(packet)
            kind = Kind.CHIRP if below == Kind.CHIRP else Kind.LONG
            size = 22 if kind == Kind.CHIRP else LONG_BYTES[below]
            payload = prefix(packet.payload, size)
            final = packet.final and len(payload) == len(packet.payload)
            # A refusal changes the cut, not its status class. In particular,
            # WS8EOC 12-17 18:35Z's 0x42 must not become 0x62 at the floor.
            status = recut_status(packet, payload)
            self._next = Proposal(kind, at, payload=payload,
                                  status=status, state=State.ISS_DATA, final=final,
                                  level=None if kind == Kind.CHIRP else below,
                                  chirp_slot=0)
            if obs.word == 'Z27' and self._empty_offer(packet):
                self._next = self._turn_back(at, packet)
            elif packet.purpose == 'fill':
                # Row 11 / rule 4: Z27 takes nothing (S2 78.712 ->
                # 82.470); the empty cut keeps its counter and offer below.
                # S2 carries data; no stock tape shows the empty case.
                self._next = self._fill_long_class(at, kind, packet.status & 3,
                                                   below if kind == Kind.LONG else None)
            self._data_ahead = KeyedAhead(obs.stream_sample, obs.word, self._next,
                                          packet, self.data_repeats, refused=True)
            return True
        # Row 6 / rule 3: a changed word takes a chirp on the same 3.750 s
        # raster; its whole read can arrive after the next key (WS8EOC-80).
        chirp = packet.kind == Kind.CHIRP and self.data_kind == Kind.CHIRP
        first_body = (packet.kind == Kind.BODY and self._first_data
                      and obs.word in ('X27', 'T27', 'W27')
                      and self.state in (State.ISS_DATA, State.ISS_DATA_ACK))
        if ((self.state != State.ISS_DATA and not first_body) or self._closing_failure
                or self._handback_offer_open or packet.final and not self._offers_turn(packet)
                or not (long and self.data_kind == Kind.LONG and packet.level == self.long_level
                        or chirp
                        or packet.kind == Kind.NORMAL and self.data_kind in (Kind.BODY, Kind.NORMAL)
                        or first_body)):
            return False
        kind = Kind.NORMAL if first_body else packet.kind
        level = packet.level
        if obs.word == 'T27' and packet.kind in (Kind.BODY, Kind.NORMAL):
            kind, level = self.normal_short_after_t27(packet)
            if kind == Kind.SHORT:
                value = announcing(level, (self.counter + 1) % 4)
                self._next = Proposal(Kind.SHORT, at, value=value, index=0, state=State.ISS_LADDER)
                self._data_ahead = KeyedAhead(obs.stream_sample, obs.word, self._next,
                                              packet, self.data_repeats)
                return True
        elif obs.word == 'T27' and self.step_up(packet) is not None:
            kind, level = Kind.LONG, self.step_up(packet)
        elif obs.word == 'W27' and (shorts := self._w27_normal_ladder(packet)):
            self._next = Proposal(Kind.SHORT, at, value=shorts[0],
                                  index=0, state=State.ISS_LADDER)
            self._data_ahead = KeyedAhead(obs.stream_sample, obs.word, self._next,
                                          packet, self.data_repeats)
            return True
        elif obs.word == 'W27' and long:
            # Row 10: S2 37.460 -> 41.220 advances bytes and lowers form.
            # Other W27 form transitions follow rule 4 without stock tape.
            level = STEP_DOWN[packet.level]
            kind = Kind.CHIRP if level == Kind.CHIRP else Kind.LONG
            if kind == Kind.CHIRP:
                level = None
        long, chirp = kind == Kind.LONG, kind == Kind.CHIRP
        payload, more = self.outbox.ahead(LONG_BYTES[level] if long else 22 if chirp
                                         else SHORT_BYTES[level or 5])
        if kind == Kind.NORMAL and level == 5:
            level = None
        counter = (self.counter + 1) % 4
        if packet.final:
            if payload or self.app_done:
                return False
            self._next = self._fill_long_class(at, kind, counter, level)
        elif not payload:
            if not first_body or kind != Kind.NORMAL or self.app_done:
                return False
            # Rows 1/10/33, rule 3: VE3KPG 12-17 14:46:09Z and
            # 15:39:29Z take FS even with no successor loan. The existing
            # empty-sender cut must replace the unread-body fallback.
            self._idle(at, offer=self.breakin == 'stock')
            self._next = replace(self._next, status=counter | (self._next.status & 0x60))
        else:
            offer = not more and (long or chirp or self.breakin == 'stock')
            status = (self.long_status(counter, more) if long else
                      counter | (0x40 if offer else 0x60 if chirp else 0))
            self._next = Proposal(kind, at,
                                  payload=payload, status=status,
                                  state=State.ISS_DATA, level=level, final=offer,
                                  repeat=chirp and self._last_chirp == (status, payload),
                                  chirp_slot=self._chirp_slot(at) if chirp else 0)
        self._data_ahead = KeyedAhead(obs.stream_sample, obs.word, self._next, packet,
                                      self.data_repeats)
        if packet.kind == Kind.CHIRP or first_body and not payload:
            # Row 7 / rule 3: a missing whole read cannot take the chirp, nor
            # the first body that 925bf5aee's empty successor stands on.
            self._wait_for_ack(obs)
        return True

    def _answers_keyed(self, reg):
        """Whether `reg` answers a copy of the packet keyed ahead of its ack."""
        ahead = self._data_ahead
        target = self._emissions.get(reg.responds_to)
        # Equal cuts recur after counter wrap. Only copies after the
        # provisional word can belong to its successor.
        return (ahead is not None and ahead.keyed is not None and target is not None
                and ahead.word_at < target.stream_sample < reg.observation.stream_sample
                and reg.outcome != Registered.DUPLICATE and reg.peer_watch_generation is None
                and target.kind == ahead.keyed.kind and target.status == ahead.keyed.status
                and target.payload == ahead.keyed.payload
                and self._current_response(reg))

    def _settle_data_ahead(self, reg, now):
        """True when a whole read confirms the ack a keyed packet stands on."""
        obs, ahead = reg.observation, self._data_ahead
        keyed = ahead.keyed
        if keyed is not None and ahead.expired:
            target = self._emissions.get(reg.responds_to)
            if not self._answers_keyed(reg):
                return False
            if (obs.provisional and obs.word == 'Y27' and not obs.unexpected
                    and reg.outcome != Registered.EXPIRED and self._offers_turn(target)):
                # Row 43: the turn request takes the offering packet, body read or not.
                return False
            if obs.word == 'Z27' and not (obs.weak or obs.unexpected
                                          or reg.outcome == Registered.EXPIRED):
                self._data_ahead = replace(ahead, refusals=self._refusal_onsets(
                    ahead.refusals, obs, reg))
                queued = self._next
                if (queued is not None and queued.repeat and (queued.kind, queued.status, queued.payload)
                        == (keyed.kind, keyed.status, keyed.payload)):
                    # The repeat was queued before this refusal was read.
                    self._retry_data(queued.stream_sample)
                return True
            if (obs.word == 'Y27' and self.state == State.ISS_HOLD and not (
                    obs.weak or obs.unexpected or reg.outcome == Registered.EXPIRED)):
                self._data_ahead = replace(ahead, asked_at=obs.stream_sample)
                if self._next is ahead.proposal:
                    self._withdrawn, self._next = self._next, None
                return True
            # Row 22: the body asking for the turn behind the successor takes it,
            # and with it the packet before.
            asks = (obs.kind == Kind.BODY and obs.frame is not None
                    and obs.frame.status.protocol in (0, 2)
                    and readable_source(obs.frame.status, obs.frame.data))
            if (obs.provisional or obs.weak or obs.unexpected
                    or reg.outcome == Registered.EXPIRED
                    or not asks and obs.word not in ('X27', 'V27', 'T27', 'W27')):
                return True
            # Rule 3: each loan keeps its ACK root when
            # the successor settles both (ede2a637, watterson-good 0 dB;
            # f03e9212, 10 dB). No stock tape covers this recovery.
            self._data_ahead = None
            # Rule 3: the predecessor's taking word precedes this answer;
            # it cannot occupy the successor's word-history slot. This
            # expiry recovery has no stock tape (hfinterop f03e9212).
            answering = self._answering
            self._answering = ahead.packet.stream_sample
            try:
                if ahead.refused:
                    self._settle_data_recut(keyed, ahead.word, ahead.word_at)
                else:
                    self._commit_data(ahead.word)
            finally:
                self._answering = answering
            if keyed.payload and not ahead.refused:
                self.outbox.transfer(len(keyed.payload))
            # Rule 3: this checked copy's answer takes its packet even
            # when a later repeat already keyed (hfinterop f03e9212).
            self._data_packet = target
            # FAILDOWN / audit 5, rows 7/11: the accepted successor
            # continues in its keyed form after both loans settle.
            if target.kind == Kind.NORMAL:
                self.data_kind, self.normal_level = Kind.NORMAL, target.level or 5
            else:
                self._take_form(Kind.CHIRP if target.kind == Kind.CHIRP else target.level)
            if (self._next is not None and self._next.repeat
                    and self._next.kind == ahead.packet.kind
                    and self._next.status == ahead.packet.status
                    and self._next.payload == ahead.packet.payload):
                # Rule 3, ede2a637: the rollback slot can
                # repeat only the still-owed loan, never its retired predecessor.
                # No stock tape covers this rollback.
                self._next = replace(keyed, stream_sample=self._next.stream_sample,
                                     header=self._repeat_header(keyed), repeat=True)
            if self._data_ack(obs):
                self._after_data_ack(obs, self.next_raster(now))
                return True
            return False
        if not (reg.replaced is not None and reg.replaced.stream_sample == ahead.word_at
                and (not obs.provisional or reg.outcome == Registered.EXPIRED)):
            answers = keyed is not None and reg.responds_to == keyed.stream_sample
            if answers and not obs.provisional or keyed is None and self._next is not ahead.proposal:
                self._data_ahead = None
            return False
        if (keyed is not None and reg.outcome == Registered.EXPIRED
                and ahead.packet.kind == Kind.BODY and keyed.kind == Kind.NORMAL):
            # Rows 2/7, rule 3: an unread old answer cannot turn a keyed
            # successor back into a first body. Retain both loans, repeat B;
            # no stock tape covers expiry after a speculative successor.
            self._next = replace(keyed, stream_sample=self.next_raster(now),
                                 header=self._repeat_header(keyed), repeat=True)
            self._data_ahead = replace(ahead, expired=True, proposal=self._next)
            # The expired read is settled; later silence repeats the
            # successor rather than waiting on it again (925bf5aee).
            if self._waiting_ack == ahead.word_at:
                self._clear_ack_wait()
            return True
        self._data_ahead = None
        if keyed is None:
            if self._next is ahead.proposal:
                self._next = None
            return False
        agrees = (obs.word == ahead.word and not obs.weak and not obs.unexpected
                  and reg.outcome != Registered.EXPIRED)
        refused = ahead.refused
        self.link_events.append(dict(event='IssAck', at=obs.stream_sample,
                                     responds_to=reg.responds_to, word=obs.word,
                                     expected=ahead.word,
                                     verdict=('refused' if agrees and refused
                                              else 'ack' if agrees else 'keyed-ahead')))
        if not agrees:
            # Rule 3: ede2a637 (watterson-good, 0 dB)
            # needs both ACK roots until the keyed successor settles the loans;
            # no stock tape covers a weak or disagreeing whole confirmation.
            self._data_ahead = replace(ahead, expired=True)
            if self._next is ahead.proposal:
                self._next = None
            return False
        if self._waiting_ack == ahead.word_at:
            self._clear_ack_wait()
        if refused:
            # Row 11 / rule 4: lowering recuts the same loan, never takes
            # its bytes or borrows queued source for an empty cut.
            # S2 82.470 recuts data; no stock empty-refusal tape.
            self._settle_data_recut(keyed, obs.word, obs.stream_sample)
            return True
        self._commit_data(obs.word)
        if keyed.kind == Kind.SHORT and ahead.packet.kind == Kind.NORMAL:
            values = (keyed.value,)
            if ahead.word == 'W27':
                values = packet_below(ahead.packet)[2]
                self._enter_w27_ladder()
            self._turn_body, self._turn_values = ahead.packet, values
            self.index = 0
            self.state = State.ISS_LADDER
            return True
        if keyed.payload:
            # A fill long carries none (VE3KPG-40 12-12 19:39Z 74.443 c1 0x41).
            self.outbox.transfer(len(keyed.payload))
        self._data_packet = keyed
        return True

    def _refusal_onsets(self, onsets, obs, reg):
        """`onsets` with this Z27 counted once: its whole read confirms the
        provisional head it replaces, never a second refusal."""
        replaced = reg.replaced.stream_sample if reg.replaced is not None else None
        if any(abs(at - obs.stream_sample) <= self.fs//10 or at == replaced for at in onsets):
            return onsets
        return onsets | {obs.stream_sample}

    def _cut_below(self, packet, at):
        """The same bytes at the same counter in the form below a long, no
        short between (row 11, S2 78.712 -> 82.470; camp seg-0029)."""
        below = packet_below(packet)[1]
        kind = Kind.CHIRP if below == Kind.CHIRP else Kind.LONG
        payload = prefix(packet.payload, 22 if kind == Kind.CHIRP else LONG_BYTES[below])
        status = recut_status(packet, payload)
        return Proposal(kind, at, payload=payload, status=status, state=State.ISS_DATA,
            level=None if kind == Kind.CHIRP else below,
            final=packet.final and len(payload) == len(packet.payload),
            purpose='fill' if packet.purpose == 'fill' else None,
            repeat=kind == Kind.CHIRP and self._last_chirp == (status, payload),
            chirp_slot=self._chirp_slot(at) if kind == Kind.CHIRP else 0)

    def _settle_data_recut(self, keyed, word, word_at):
        # S2 74.960: a rejected trial owns only the smaller source loan.
        # A missing whole confirmation cannot turn that recut into credit
        # for the full predecessor; expiry recovery is inference.
        self._trial_success = None
        self._requeue()
        if keyed.payload:
            self.outbox.transfer(len(keyed.payload))
        if keyed.kind == Kind.NORMAL:
            self.data_kind, self.normal_level = Kind.NORMAL, keyed.level or 5
        else:
            self._take_form(Kind.CHIRP if keyed.kind == Kind.CHIRP else keyed.level)
        self._chirp_origin = keyed.stream_sample if keyed.kind == Kind.CHIRP else None
        self._announced = False
        self.data_repeats = 0
        self._data_refusals.clear()
        self._data_packet = keyed
        self._cut_word = word
        if word_at > self._peer_word_at:
            self._peer_word, self._peer_word_at = word, word_at
            self._hear(word)

    def step_up(self, packet):
        # Speed ladder above SL5 is policy; higher-level negotiation is unverified.
        if packet.kind == Kind.LONG and packet.level >= 5:
            from . import p4longrates
            level = min(packet.level + 1, 10) if self.speed_ladder else packet.level
            # Row 9/rule 4, cache gate: no construction during a link;
            # there is no stock tape for negotiation above SL5.
            return level if p4longrates.available(level) else packet.level
        # Row 9/rule 4 supports SL4 -> normal long.
        if self.normal_long and packet.kind == Kind.LONG and packet.level >= 4:
            return 5
        if packet.kind in (Kind.LONG, Kind.CHIRP):
            return STEP_UP[packet.level if packet.kind == Kind.LONG else Kind.CHIRP]
        return None

    def normal_short_after_t27(self, packet):
        if packet.kind == Kind.BODY:
            # Row 15 has no SCS sender tape. Rule 4 on the short class: T27 to
            # a robust short draws the next short form up on the 1.250 s
            # raster (k0003 1486.810 -> 1488.061, S2 4.362 -> 5.610), and no
            # tape T27 moves a short-class packet to a long. The body's
            # continuation is SL5 (row 13), so up is the SL6 normal short
            # (S1 88.680). VE3KPG-40 12-17 15:36Z and 12-18 16:42Z kept
            # keying on the short raster through our c1 long and never read it.
            return Kind.NORMAL, 6
        # Row 17 has no SCS sender tape: up is our untaped
        # choice pending the row-17 probe. S1 88.680 supplies the SL6 short;
        # row 1 supplies same, row 4's map supplies announce (SL5 has no
        # announcer, so SL4), and WS8EOC 12-16 15:15Z flew long at 54.386.
        policy = self.after_t27_normal_short
        return ((Kind.NORMAL, 6) if policy == 'up' else
                (Kind.NORMAL, packet.level or 5) if policy == 'same' else
                (Kind.SHORT, 4) if policy == 'announce' else (Kind.LONG, 5))

    def _take_form(self, form):
        if form == Kind.CHIRP:
            self.data_kind = Kind.CHIRP
            # Row 7 keeps the lowest form outstanding on its long raster.
            self.ladder = ()
        else:
            self.data_kind, self.long_level = Kind.LONG, form

    def _step_down(self, at, *, refused=False, defer=False):
        """Keep the unacknowledged bytes and send them in the next form down.

        A refused normal short goes again as an SL4 long behind v8
        and v59 (S1 93.350-95.849): every tape change from a short to a long
        or chirp goes behind an announcing short its receiver answers U27
        (rows 4, 14, 16; 20/20), and VE3KPG answered our unannounced c1 SL4
        longs Z27 at +3.425 (80 m 12-19 05:19Z 53.792, 40 m 06:08Z 81.238).
        No tape lowers SL6 to SL5 at its counter. A refused long goes at its
        own counter in the form below with no short between (S2 82.470). So
        does a long nobody answers, down to the chirp: N9VC keyed one content
        as SL3 twice, SL2 twice and then chirps, all c2, 3.72-3.79 s apart
        with no short between (camp seg-0029 921.869-944.400)."""
        packet = self._data_packet
        if self._drained(packet) and packet.kind == Kind.NORMAL:
            return False
        if defer and self._empty_offer(packet):
            self._next = self._turn_back(at, packet)
            self._form_recut = self._next, packet, refused
            return True
        if self._empty_offer(packet):
            # Rule 4 re-cuts refused bytes; an empty offer has none. Rows
            # 18/20 (k0003 1488.061) offer the turn back with a 0x40 normal
            # short, and Z27 takes nothing, so the counter stays. VE3KPG-40
            # 12-18 15:47Z walked an empty c2 0x42 from SL5 to chirp under
            # seven Z27 while the peer owed FS, yet read our short-class
            # bodies. No stock tape shows Z27 to an empty offer.
            self._train_active = False
            self._clear_ack_wait()
            self._speculative.clear()
            self._rollback_until = None
            self._data_refusals.clear()
            self.data_repeats = 0
            self._data_packet = None
            self.link_events.append(dict(event='step-down', at=at, refused=refused,
                                         form=packet.level, below=Kind.NORMAL))
            self._next = self._turn_back(at, packet)
            return True
        if packet is None or packet.kind not in (Kind.BODY, Kind.NORMAL, Kind.LONG):
            return False
        if packet.kind == Kind.BODY:
            # Row 16, B1 22:35.217 -> Z27 -> v53 -> chirp c1:
            # refusal retains the prefix; the announcement advances the counter.
            value = announcing(Kind.CHIRP, (packet.status + 1) % 4)
            if defer:
                self._next = Proposal(Kind.SHORT, at, value=value, state=State.ISS_LADDER)
                self._form_recut = self._next, packet, refused
                return True
            self._train_active = False
            self._clear_ack_wait()
            self._requeue()
            self._data_packet = None
            self.data_repeats = 0
            self._data_refusals.clear()
            self._take_form(Kind.CHIRP)
            self._turn_body, self._turn_values = packet, (value,)
            self.state, self.index = State.ISS_LADDER, 0
            self._short(at, 0)
            return True
        if defer:
            if packet.kind == Kind.NORMAL:
                self._next = Proposal(Kind.SHORT, at, value=packet_below(packet)[2][0],
                                      state=State.ISS_LADDER)
                self._form_recut = self._next, packet, refused
                return True
            # Rules 1/3/4: pre-arming cannot retire a packet before its
            # answer arrives. The lower cut owns source only when keyed;
            # WS8EOC 00:48Z's changed T27 must still take the old cut.
            below = packet_below(packet)[1]
            kind = Kind.CHIRP if below == Kind.CHIRP else Kind.LONG
            payload = prefix(packet.payload, 22 if kind == Kind.CHIRP else LONG_BYTES[below])
            status = recut_status(packet, payload)
            self._next = Proposal(kind, at, payload=payload, status=status, state=State.ISS_DATA,
                level=None if kind == Kind.CHIRP else below,
                final=packet.final and len(payload) == len(packet.payload),
                purpose='fill' if packet.purpose == 'fill' else None,
                repeat=kind == Kind.CHIRP and self._last_chirp == (status, payload))
            self._form_recut = self._next, packet, refused
            return True
        form, below, shorts = packet_below(packet)
        self._train_active = False
        self._clear_ack_wait()
        self._speculative.clear()
        self._rollback_until = None
        self._requeue()
        self._data_packet = None
        self.data_repeats = 0
        self._data_refusals.clear()
        # Row 11 / rule 4: a refused SL2 long goes to chirp the same way, on
        # the long raster; the shorts we inserted cost WS8EOC-80 12-16 00:48Z
        # its grid.
        self._take_form(below)
        self.link_events.append(dict(event='step-down', at=at, refused=refused,
                                     form=form, below=below))
        if form is not None:
            self._chirp_origin = None
            self._announced = False
            if packet.purpose == 'fill':
                # Row 11 / rule 4: the refused offer stays empty below;
                # bytes queued since that cut have not been offered. S2
                # 82.470 recuts data; no stock tape shows the empty case.
                kind = Kind.CHIRP if below == Kind.CHIRP else Kind.LONG
                self._next = self._fill_long_class(at, kind, packet.status & 3,
                                                   below if kind == Kind.LONG else None)
            else:
                # Row 11 / rule 4: a recut owns this source prefix;
                # bytes arriving behind the cut belong to a later take.
                self.outbox.transfer(min(len(packet.payload),
                    22 if below == Kind.CHIRP else LONG_BYTES[below]))
                self._data(at)
                self._next = replace(self._next, status=recut_status(packet, self._next.payload),
                    final=packet.final and len(self._next.payload) == len(packet.payload))
            return True
        self._turn_body, self._turn_values = packet, shorts
        self._ladder_recut = packet
        self.index = 0
        self.state = State.ISS_LADDER
        self._short(at, 0)
        return True

    def _drained(self, packet):
        return (packet is not None and packet.purpose == 'fill' and not packet.payload
                and not self._bytes_waiting() and not self._closing_failure)

    def _empty_offer(self, packet):
        return (self._drained(packet) and packet.kind in (Kind.LONG, Kind.CHIRP)
                and packet.status & 0x60 == 0x40)

    def _turn_back(self, at, packet):
        return Proposal(Kind.NORMAL, at, status=0x40 | packet.status & 3, state=State.ISS_HOLD,
                        header='A', purpose='fill')

    def _w27_normal_ladder(self, packet):
        """The shorts that carry the bytes after a W27-taken normal short to SL4.

        Row 10 takes the packet and lowers the next bytes one form, at the
        next counter (S2 37.460 -> 41.220). A normal short's lower form is
        reached only through row 12's announcing pair (S1 93.350, 94.600),
        whose first short is that next counter. VE3KPG-80 12-18 05:59:26Z
        187.166 drew Z27 for a new c0 normal keyed in the taken form."""
        if (packet.kind != Kind.NORMAL or packet.level == 6 or packet.final
                or packet.purpose == 'fill' or not self.outbox.queued):
            return None
        return packet_below(packet)[2]

    def _enter_w27_ladder(self):
        self._take_form(STEP_DOWN[None])

    def _unanswered_normal(self):
        """The first, untaken short behind a lowered normal packet."""
        return (self._turn_body is not None and self._turn_body.kind == Kind.NORMAL
                and len(self.ladder) == 2 and self.index == 0
                and 8 <= self.ladder[0] <= 11)

    def _walk_down(self, at, heard):
        """Only a held word or Z27 permits descent at the same counter.

        In silence the peer may already be repeating the short's taking
        word, indistinguishable from a take of the first data packet.
        """
        last = self.last
        if self.state != State.ISS_LADDER or self._opening or last.kind != Kind.SHORT:
            return False
        if self._walked == last.stream_sample:
            # Arming the fallback must preserve a walk already decided.
            return True
        if heard is None:
            if not self.idling() or not self._idle_over(silent=True):
                return False
        elif heard != 'Z27' and heard != self._heard_before():
            return False
        if self._turn_body is not None and not self._bytes_waiting():
            # A drained turn has no form to lower. A short nobody takes goes
            # again, from v8-v11 or an announcing one as v12-v15 at its counter;
            # only T27 leads on to the normal. VE3KPG-80 12-24 answered the
            # normals keyed behind untaken shorts Z27 to the end of the call,
            # 33 from 73.742 (06:18Z) and 32 from 576.228 (01:22Z).
            short = 12 + (2 - short_counter(last.value)) % 4
            if self.repeats < SHORT_COPIES-1:
                return False
            if heard is None or self._idle_over():
                if heard is None:
                    self._close_pending = None
                self._body(at, 0x20, State.ISS_CLOSE)
                return True
            if last.value == short:
                return False
            self._turn_values, self.index = (short,), 0
            self._short(at, 0)
            return True
        if last.header != 'B':
            return False
        self._walk_undo = None if heard == 'Z27' or self.index + 1 >= len(self.ladder) else (
            last.stream_sample, {name: getattr(self, name) for name in self._WALK_HELD})
        if self.idling() and self._payload_kind in (Kind.BODY, Kind.NORMAL):
            self._leave_ladder(at)
        elif self._unanswered_normal():
            # Row 12's v8 -> v59 selects SL4 at c+2. No tape shows
            # a refused v8; spending A/B here extends that planned pair,
            # rather than applying v13 -> SL2 and skipping SL4 entirely.
            short = self.ladder[1]
            self._take_form(4)
            self._turn_values = (short,)
            self.index = 0
            self._short(at, 0)
        elif (self.data_kind == Kind.CHIRP and self.ladder == LADDER_CHIRP
                and self.index + 1 < len(self.ladder)):
            # Rows 3/46: retain the configured 13/49/53 walk's form
            # and source ownership while extending A/B descent to BODY.
            self._short(at, self.index + 1)
        elif (self.breakin != 'stock' and self.data_kind == self._payload_kind == Kind.CHIRP
                and self.ladder == LADDER_CHIRP and self._bytes_waiting()):
            # Rows 3/46 govern stock descent; the non-stock 1001
            # loaded-chirp entry retains its established floor control.
            return False
        elif announced(last.value) == Kind.CHIRP:
            self._leave_ladder(at)
        else:
            # Rows 3/46, mon 4000.717-4008.223: an unchanged V27 walks
            # even an idle v13 down after A/B, independently of retry policy.
            below, short = rung_below(last.value)
            # Rows 3/46: a configured chirp ladder already owns its
            # floor; its A/B walk must not prepare an intervening long.
            if self.idling() and self._payload_kind == Kind.CHIRP:
                self._fresh_forms()
            elif self.data_kind != Kind.CHIRP:
                self._take_form(below)
            self._turn_body, self._turn_values = self._turn_body or last, (short,)
            self.index = 0
            self._short(at, 0)
        self._walked = last.stream_sample
        return True

    _WALK_HELD = ('index', '_turn_body', '_turn_values', '_ladder', 'data_kind', 'long_level',
                  '_rung_word', '_walked')

    def _late_rung_take(self, reg, obs, now):
        """Undo an A/B walk when the whole word to the walked B copy takes it.

        Rule 3: a changed word takes the rung whenever it is read, and the
        next rung goes one counter on (k0003 1461.861 v13 c1 -> 1462.187
        v60 c2). K4MSU-40 12-19 22:30Z took v13/B c1 with X27 at 92.859,
        read whole after v49/A was decided; the walk kept c1 through v49,
        v53 and the chirp, and K4MSU, holding c2, answered Z27 to every
        c1 chirp. The walked copies on the air are answered as stale."""
        undo = self._walk_undo
        if (undo is None or reg.responds_to != undo[0] or obs.provisional or obs.weak
                or self._walked != undo[0] or self._rung_word is not None
                or self.index or not self._advances(obs.word)):
            return False
        self._walk_undo = None
        for name, value in undo[1].items():
            setattr(self, name, value)
        self._walk_stale = undo[0], self.next_raster(now)
        self.link_events.append(dict(event='late-rung-take', at=obs.stream_sample,
                                     word=obs.word, responds_to=undo[0]))
        return True

    def _finish_data_turn(self, at):
        self._next = None
        self._clear_ack_wait()
        self._hold_until = None
        self._clear_offer()
        self.state = State.IRS_ANSWER
        self._open_receive_epoch(at)
        self._awaiting_peer_turn = True
        self.link_events.append(dict(event='data-turn-ended', at=at))

    def _clear_ack_wait(self):
        self._waiting_ack = self._waiting_until = self._deferred_ack = None
        self._waiting_observation = None
        self._deferred_slot = None

    def _wait_for_ack(self, obs):
        self._waiting_observation = obs
        self._waiting_ack = obs.stream_sample
        kind = Kind.SHORT if self.state == State.ISS_LADDER else self.data_kind
        self._waiting_until = obs.stream_sample + round(
            (WORD_HORIZON_S + self.timing.period(kind)) * self.fs
        )

    def _v37_exhausted(self):
        return (self.state == State.ISS_CLOSE and self.last.kind == Kind.SHORT
                and self.last.value == 37 and not self._close_refusals and self.repeats >= 2)

    def armed_repeat(self):
        """The next slot held by an opening, ladder, hold or data repeat (or the close its
        exhausted budget owes), until an ACK read in time swaps it; None when
        nothing is owed."""
        if (self._opening and self._opening_wait and self._opening_repeat
                and self.state == State.ISS_LADDER and self.last is not None
                and self.last.kind == Kind.SHORT and self.last.value == 38
                and self._next is None and not self.pending and self._deferred is None):
            due = self._own_slot()
            return due if self._opening_end is None or due < self._opening_end else None
        if (self.state == State.ISS_HOLD and self.last is not None and self.last.kind == Kind.NORMAL
                and self.last.state == State.ISS_HOLD and self._next is None
                and not self._asked_behind_ahead() and not self.pending and self._deferred is None):
            return self._own_slot()
        # Rows 2/3, mon 4000.717-4008.223: a slow word read must not
        # cost a ladder rung its B copy or the next form's A copy.
        if (self.state == State.ISS_LADDER and not self._opening
                and self.last is not None and self.last.kind == Kind.SHORT
                and (self._next is None or self._next.kind == Kind.SHORT
                     and (self._next.value == self.last.value
                          and (self._next.header == 'B' or self._next.repeat)
                          or self._walked == self.last.stream_sample))
                and self._waiting_ack is None and not self.pending and self._deferred is None):
            return self._own_slot()
        # A sender keys its next packet whether or not the word to the last
        # was read in time: unanswered it is the same packet again. VE3KPG-40
        # 12-12 19:08Z: U27 to each chirp ended 83 ms before our next slot,
        # its read decided every other one late (79.442 ... 116.942), and the
        # close's v37 skipped 123.192-133.192 the same way.
        if (self.state == State.ISS_CLOSE and self.last is not None
                and self.last.kind == Kind.SHORT and self.last.state == State.ISS_CLOSE
                and self._next is None and not self.pending and self._deferred is None):
            # No repeat competes with confirmation of the last v37's answer.
            if self._v37_exhausted():
                return None
            return self._own_slot()
        # Row 6, WS8EOC 00:21Z 174.988: the prepared next chirp owns its
        # slot while its provisional ACK still awaits the whole read.
        if (self._data_ahead is not None and self._next is self._data_ahead.proposal
                and self._next.kind == Kind.CHIRP):
            return self._next.stream_sample
        if (self.state not in (State.ISS_DATA, State.ISS_DATA_ACK) or self._next is not None
                or self._data_packet is None
                or self._data_packet.kind not in (Kind.BODY, Kind.NORMAL, Kind.CHIRP, Kind.LONG)
                or self.last is None
                or self.last.payload != self._data_packet.payload
                and not (self._data_ahead is not None and self._data_ahead.keyed is self.last)):
            return None
        return self._own_slot()

    def _asked_behind_ahead(self):
        """The peer is sending its request body over our next slot."""
        ahead = self._data_ahead
        return (ahead is not None and ahead.asked_at is not None
                and ahead.asked_at > self.last.stream_sample)

    def _long_cycle_request(self):
        phase = self.peer_phase
        return (phase is not None and phase.kind == Kind.BODY
                and phase.cycle == round(self.timing.period(Kind.LONG)*self.fs)
                and phase.identity[0] == Kind.BODY)

    def answer_at(self, onset, kind):
        return self.answer_due(onset, self.t[kind])

    def answer_due(self, onset, delay):
        return self.answer_origin(onset) + round(delay * self.fs)

    def answer_origin(self, onset):
        # On the caller's grid the peer follows our word or answers our
        # packet. Propagation moves both arrivals, never the following key.
        last = self.last
        if self.timing.path_s and last is not None:
            cycle = round(self.timing.cycle_s*self.fs)
            for gap in (self.timing.after_our_word(Kind.SHORT), self.timing.peer_key(last.kind)):
                first = last.stream_sample + round(gap*self.fs)
                slot = first + round((onset-first)/cycle)*cycle
                if self.timing.in_window(onset-slot, self.fs):
                    return slot
        return onset

    def next_raster(self, now):
        if self._counter_raster is not None and self.state == State.IRS_BREAKIN:
            return self._counter_due(now)
        if ((self._breaking_in() or self.peer_watch is not None
             or self.state == State.IRS_ANSWER and self._long_cycle_request())
                and self.peer_phase is not None
                and self.peer_phase.generation == self._peer_generation):
            return self.breakin_due(now)
        if self.last is None:
            return now + self.lead
        if (self.state == State.IRS_ANSWER and self.last.state in ISS_TURN
                and self.peer_phase is not None and self.peer_phase.kind == Kind.BODY):
            # Rule 1 / rules 3–4: the first IRS answer belongs to the
            # confirmed Y27, not to the preceding ISS packet's raster.
            first = self.answer_at(self.peer_phase.onset, Kind.BODY)
            cycle = self.peer_phase.cycle
            floor = max(now+self.lead, self._refused_due or 0)
            return self._slot_from(first, cycle, floor)
        ctx = self.close_context
        if (self.state == State.ISS_CLOSE and ctx is not None and ctx.head_at is not None
                and ctx.head_at > self.last.stream_sample):
            # Rows 22/47: the Y27 + body answering our last packet owns its
            # span; the close answers that body at +0.925. Copies on our own
            # raster met VE3KPG-40 12-23 20:05Z's bodies at 122.441 and 126.191.
            due = self.answer_at(ctx.head_at, Kind.BODY)
            cycle = round(self.timing.cycle_s * self.fs)
            floor = max(now + self.lead, self._refused_due or 0)
            return self._slot_from(due, cycle, floor)
        if (self.state == State.ISS_LADDER and self._ladder_head_onset is not None
                and self._ladder_head_onset > self.last.stream_sample):
            # An unnamed/Y27 head may carry a body through the next short slot.
            due = self.answer_at(self._ladder_head_onset, Kind.BODY)
            cycle = round(self.timing.cycle_s * self.fs)
            floor = max(now + self.lead, self._refused_due or 0)
            return self._slot_from(due, cycle, floor)
        if (self._opening and self.state == State.ISS_LADDER and self.last.kind == Kind.SHORT
                and self._ladder_head_onset is not None):
            # A short that waited behind a head it could not read goes back to
            # its own raster. Another 1.25 s on, it would cover the head of
            # every later copy of the called station's body.
            first = max((at for at in self._emissions if at < self._ladder_head_onset),
                        default=self.last.stream_sample)
            cycle = round(self.timing.cycle_s*self.fs)
            floor = max(now + self.lead, self._refused_due or 0, self._own_slot())
            return self._slot_from(first, cycle, floor)
        # After X27 listen on the word's raster for v37. The goodbye can
        # still repeat on its own cycle (12-16 19:45Z, 197.767 and 201.517).
        receiving = (self._requesting() or self.state == State.IRS_ANSWER
                     or self.state == State.IRS_CLOSE and self.last.state != State.IRS_CLOSE)
        cycle = round((self._peer_cycle if receiving else self.timing.period(self.last.kind)) * self.fs)
        floor = max(now + self.lead, self._refused_due or 0)
        phase = self.peer_phase
        if (self.state == State.IRS_ANSWER and self.last.kind in (Kind.LONG, Kind.CHIRP)
                and phase is not None and phase.kind == Kind.BODY
                and phase.onset > self.last.stream_sample):
            # Our long is no raster for the word its request draws: timed from
            # the long, V27 covered every copy of the request.
            first = self.answer_at(phase.onset, Kind.BODY)
        else:
            first = self._resume_at or self.last.stream_sample + cycle
        return self._slot_from(first, cycle, floor)

    @staticmethod
    def _slot_from(first, cycle, floor):
        return first + max(0, (floor - first + cycle - 1) // cycle) * cycle

    def _own_slot(self, floor=0):
        """First usable key on the last emission's raster, including repeats."""
        cycle = round(self.timing.period(self.last.kind) * self.fs)
        return self._slot_from(self._resume_at or self.last.stream_sample + cycle, cycle,
                               max(floor, self._refused_due or 0))

    def counter_slot(self):
        """The next slot our counter body, its request or our close owns, None otherwise."""
        if self.last is None:
            return None
        if (self.state == State.IRS_BREAKIN and self._counter_raster is not None
                and self.last.state == State.IRS_BREAKIN
                and self.last.purpose in ('counter-body', 'counter-request')):
            if self._next is None:
                return self._own_slot()
            if self._refused_due is not None and self._next.state == State.IRS_BREAKIN:
                return self._next.stream_sample
        if self._next is not None:
            return None
        if self.state == self.last.state == State.ISS_CLOSE:
            # VE3KPG-40 12-12 19:08Z: the word window of a 0x20 body ends
            # 100 ms before its repeat; at 40 ms of capture lag its read
            # finished past the decision and every other repeat went unkeyed.
            return self._own_slot()
        return None

    def _turn_raster(self, now):
        self.revoke_peer_watch()
        self.peer_phase = None
        self._announced_phase = None
        self._peer_consumed = None
        self._peer_cycle = self.timing.cycle_s
        return self.next_raster(now)

    def _idle_long_request(self):
        return (self.state == State.IRS_BREAKIN and self._requested_last()
                and self.last.kind == Kind.BODY and self._long_peer_open()
                and self._invited() and self._offer_unanswered is None
                and not self._bytes_waiting() and self._counter_raster is None)

    def idle_request_slot(self):
        """The request has a short grant clock until a repeated long occupies it."""
        if self._idle_long_request() and self.peer_phase.onset < self.last.stream_sample:
            heard = self.heard()
            if heard is None or heard[0] < self.last.stream_sample:
                return self._own_slot()
        return None

    def breakin_due(self, now, *, lead=None):
        if self._counter_raster is not None and self.state == State.IRS_BREAKIN:
            return self._counter_due(now, lead=lead)
        phase = self._announced_phase
        if phase is None or phase.generation != self._peer_generation:
            phase = self.peer_phase
        if phase is None or phase.generation != self._peer_generation:
            return self.next_raster(now) if self.last is not None else now + (self.lead if lead is None else lead)
        lead = self.lead if lead is None else lead
        standing = self._normal_offer_standing()
        # Protection can refuse a slot. Schedule from the latest possible
        # burst, then require agreement with every unresolved onset below.
        raster = None if standing else self.answer_raster()
        if raster is None or raster == (phase.onset, round(self.timing.period(phase.kind)*self.fs)):
            onset, cycle, kind = phase.onset, phase.cycle, phase.kind
        else:
            onset, cycle = raster
            kind = Kind.LONG if cycle == round(self.timing.period(Kind.LONG)*self.fs) else Kind.NORMAL
        first = self.answer_at(onset, kind)
        floor = max(now + lead, self._refused_due or 0)
        if self._peer_consumed is not None:
            floor = max(floor, self._peer_consumed + 1)
        due = self._slot_from(first, cycle, floor)
        own = self.idle_request_slot()
        if own is not None and floor <= own < due:
            return own
        if (self.peer_watch is not None and not standing
                and (candidates := self.answer_candidates())):
            tolerance = round(.035*self.fs)
            # Candidate grids can overlap inside the placement tolerance even
            # when neither nominal slot lies in every grid. Choose that common
            # interval. Disjoint phases remain pending for new burst evidence.
            for trial in (due, due+cycle):
                low, high = max(floor, trial-tolerance), trial+tolerance
                for head, period in candidates:
                    form = Kind.LONG if period == round(self.timing.period(Kind.LONG)*self.fs) else Kind.NORMAL
                    start = self.answer_at(head, form)
                    slot = start+max(0, round((trial-start)/period))*period
                    low, high = max(low, slot-tolerance), min(high, slot+tolerance)
                if low <= high:
                    return min(max(trial, low), high)
        return due

    def _counter_due(self, now, *, lead=None):
        # Rows 28/30: K4MSU-80 12-12 77.859 -> body 78.784;
        # the ungranted requester still owns the short request slot at 80.034.
        cycle = round(self.timing.cycle_s*self.fs)
        first = self.answer_at(self._counter_raster, Kind.BODY)
        floor = max(now+(self.lead if lead is None else lead), self._refused_due or 0,
                    self.last.stream_sample+1 if self.last is not None else 0)
        return self._slot_from(first, cycle, floor)

    def _breaking_in(self):
        return (self.state == State.IRS_BREAKIN and self.last is not None
                and self.last.state == State.IRS_BREAKIN)

    def reschedule_breakin(self, now, *, lead=None):
        candidate = self.breakin_due(now, lead=lead) if self.peer_phase is not None else None
        if (self._next is None and self.state == State.IRS_ANSWER
                and self.breakin != 'stock'
                and self._wants_turn(candidate) and self.peer_phase is not None
                and (not self.managed_application or self.app_done or self._peer_data_complete())
                and (not self.pending or self.peer_phase.kind in (Kind.LONG, Kind.CHIRP)
                     and all(s in self._decided for s in self.pending))
                and self._deferred is None):
            self._break_in(candidate)
        if (self._next is not None and self._next.state == State.IRS_BREAKIN
                and self.peer_phase is not None):
            due = self.breakin_due(now, lead=lead)
            if due > self._next.stream_sample:
                self._next = replace(self._next, stream_sample=due)

    def _record_peer_phase(self, reg, now):
        obs = reg.observation
        if self._announcing_repeat(obs):
            return
        phase = self._announced_phase
        if (phase is not None
                and obs.kind in (Kind.LONG, Kind.CHIRP) and not obs.weak and not obs.unexpected
                and (obs.kind == phase.kind or obs.placed or obs.frame is not None or obs.lattice > 0)
                and obs.stream_sample >= phase.onset
                and reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED)):
            # Row 4/rule 1: WS8EOC-80 12-13 01:10Z's 43.511 SL3
            # replaces the predicted onset; its real answer gap stays owned.
            # An empty guess cannot replace the announced form (2031's LONG
            # at 66.009 would lose the held U27 and 75.673 request).
            self._announced_phase = replace(phase, onset=obs.stream_sample, kind=obs.kind)
        if (not obs.provisional and not obs.weak and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED)
                and (obs.frame is not None or obs.kind == Kind.SHORT and obs.value is not None
                     or obs.kind == Kind.WORD and self._bare_word(obs)
                     and (obs.extent_s is not None and obs.extent_s >= .240
                          or obs.word_span_supported or obs.symbols_read == 27))):
            self._announced_phase = None
        # Row 28 / WS8EOC 15:29Z: a counter's body owns one answer;
        # it does not predict another peer body across our data response.
        prior = self.peer_phase
        request = (obs.kind == Kind.BODY and obs.frame is not None
                   and obs.frame.status.protocol == 2)
        if obs.kind == Kind.BODY and self._counter_reply(reg):
            return
        if request and (prior is None or prior.generation != self._peer_generation
                        or prior.cycle != round(self.timing.period(Kind.LONG)*self.fs)
                        or obs.stream_sample <= prior.onset):
            return
        # Rule 1 / row 43: a checked frame owns its form and offer's
        # answer phase over an unchecked guess at that onset.
        checked_replacement = (reg.outcome == Registered.CONTRADICTED
                               and reg.replaced is not None
                               and reg.replaced.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                               and reg.replaced.frame is None and obs.frame is not None)
        if (self.state not in (State.IRS_ANSWER, State.IRS_YIELD,
                               State.IRS_BREAKIN, State.IRS_CLOSE)
                or obs.provisional or obs.weak or obs.unexpected
                or not (checked_replacement or reg.outcome in (
                    Registered.NEW, Registered.CONFIRMED, Registered.ENRICHED))):
            return
        # Rule 1 / W05 05:24Z: the checked Y27 body replaces the
        # abandoned packet raster just as a checked normal or long does.
        if obs.kind in (Kind.BODY, Kind.NORMAL, Kind.LONG, Kind.CHIRP):
            if obs.frame is None:
                return
            identity = (obs.kind, obs.stream_sample, obs.frame.status.byte, obs.frame.data)
        elif obs.kind == Kind.SHORT:
            if (not obs.placed or obs.header not in ('A', 'B')
                    or obs.value is None or not 0 <= obs.value < 64):
                return
            identity = (obs.kind, obs.stream_sample, obs.header, obs.value)
        else:
            return
        if prior is not None and prior.generation == self._peer_generation:
            replacing = (reg.replaced is not None and obs.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                         and reg.replaced.stream_sample == prior.onset
                         and reg.replaced.kind == prior.kind)
            if (obs.stream_sample < prior.onset and not replacing or identity == prior.identity):
                return
        self._grant_receive_origin = None
        if obs.kind != Kind.BODY:
            self._counter_raster = None
        # A request behind a long moves the answer onset but keeps the repeat period.
        cycle = prior.cycle if request else round(self.timing.period(obs.kind) * self.fs)
        self.peer_phase = PeerPhase(obs.stream_sample, obs.kind, cycle, self._peer_generation, identity)
        self._peer_cycle = cycle / self.fs
        # Reception never opens a crossing watch; only our keyed request does.
        if (self.peer_watch is not None and self.state != State.IRS_ANSWER
                and (obs.kind in (Kind.LONG, Kind.CHIRP)
                     or self.peer_watch.cycle == round(self.timing.cycle_s*self.fs)
                     and obs.kind in (Kind.NORMAL, Kind.SHORT)) and not self.app_done):
            old = self.peer_watch
            self.peer_watch = PeerWatch(obs.stream_sample, self.peer_phase.cycle, obs.cfo_hz,
                next(_peer_watch_generations), old.attempts, old.last_attempt)
        else:
            self.revoke_peer_watch()
        if self._next is not None and self._next.state == State.IRS_BREAKIN:
            self._next = replace(self._next,
                                 stream_sample=self.breakin_due(max(obs.stream_sample, now)))

    def peer_emitted(self, at):
        if self._peer_emission_at is None or at > self._peer_emission_at:
            self._peer_emission_at = at

    def peer_recent(self, at):
        return (self._peer_emission_at is not None
                and at - self._peer_emission_at < round(16 * self.timing.cycle_s * self.fs))

    def _opened(self, reg):
        # The word a break-in packet begins with is read first, and takes both the
        # turn and the credit for our last packet.
        ours = [p.payload for p in self._emissions.values()
                if p.payload and p.kind in DATA_KINDS and p.state.name.startswith('ISS')]
        sending = not self.state.name.startswith('IRS') or not self.outbox.inflight and bool(ours)
        # A body its V27 took goes again in the packet that the ladder announces.
        sent = any(payload.startswith(bytes(self.outbox.arq._outbuf)) for payload in ours)
        return opened(self.outbox.arq, reg, sending=sending, sent=sent)

    def observe(self, reg, *, now=None):
        if self._slot_decision is not None:
            self.cancel_slot()
        if self._slot_backlog:
            self._slot_backlog.append((reg, reg.observation.stream_sample if now is None else now))
            return
        reg = self._opened(reg)
        obs = reg.observation
        # An unread coding cannot grant a turn, close the link or spend
        # source credit. Keep the packet's place on the answer raster.
        if (obs.frame is not None and obs.frame.status.source_mode
                and not readable_source(obs.frame.status, obs.frame.data)):
            if not obs.provisional and reg.outcome != Registered.DUPLICATE:
                self.link_events.append(dict(event='source-unread', at=obs.stream_sample,
                    status=obs.frame.status.byte, mode=obs.frame.status.source_mode))
            obs = replace(obs, frame=None)
            reg = replace(reg, observation=obs)
        checked = (not obs.provisional and not obs.weak and not obs.unexpected
                   and reg.outcome in (Registered.NEW, Registered.CONFIRMED,
                                       Registered.ENRICHED, Registered.EXTENDED))
        packet = (not obs.provisional and obs.kind in DATA_KINDS and obs.frame is not None
                  and reg.outcome not in (Registered.EXPIRED, Registered.CONTRADICTED))
        if self.state == State.IRS_CLOSE and not self._closing_failure:
            # Only a close that is read draws a key here. Another burst behind
            # the V27 to v37 ends the link (VE3KPG 18:15Z's idle suffix).
            if obs.weak or obs.unexpected:
                return
            if obs.provisional:
                if obs.kind in (Kind.LONG, Kind.CHIRP):
                    # A head holds both a refused word and the quiet limit until its answer slot.
                    self.pending.setdefault(obs.stream_sample,
                        dict(word=None, accepted=False, text=False, body=obs))
                    if self._next is not None and self._long_owns_answer(self._next.stream_sample):
                        self._next = None
                return
            if not (obs.kind == Kind.SHORT and obs.value in (29, 37)
                    or packet and obs.frame.status.protocol == 1):
                if (self.peer_close_keyed is not None and obs.stream_sample > self.peer_close_keyed
                        and (packet or obs.kind == Kind.SHORT and obs.value is not None
                             or obs.kind == Kind.WORD and obs.word is not None)):
                    self.link_down('peer closed')
                return
        if checked and packet and obs.kind == Kind.BODY and reg.responds_to is None:
            target = max((p for p in self._emissions.values()
                          if p.stream_sample < obs.stream_sample),
                         key=lambda p: p.stream_sample, default=None)
            if (target is not None and target.kind == Kind.BODY
                    and target.state == State.IRS_BREAKIN and target.status == 0x40
                    and not target.payload
                    and self._emission_epoch.get(target.stream_sample) == self._receive_epoch
                    and self._in_answer_slot(obs.stream_sample, target)):
                # Rows 28/29 / K4MSU 00:53Z: F> at 7,569,913 answers
                # our 7,525,525 request, even when its reader lost the association.
                reg = replace(reg, responds_to=target.stream_sample)
        if (checked and packet and obs.kind == Kind.BODY and self.peer_watch is not None
                and self.state == State.IRS_BREAKIN and self.last is not None
                and (self.last.purpose == 'counter-body' and self.last.current_slot is not None
                     and abs(obs.stream_sample-self.last.current_slot) <= round(.035*self.fs)
                     or self._counter_reply(reg) and self.last.status == 0x40
                     and abs(self.last.stream_sample-self.answer_at(obs.stream_sample, Kind.BODY)) <= round(.035*self.fs))):
            # The counter read whole after our data body answered it is the
            # reply its head was taken for (row 28), not a packet of the
            # peer's: its raster guards nothing. WS8EOC-80 12-19 06:26Z
            # 144.058 kept it, and it vetoed the 147.483 answer unkeyed.
            # So does the 0x40 body keyed again before the counter was read:
            # K4MSU-80 12-24 01:19Z 97.209 vetoed 99.384.
            self._release_counter_guard()
            if self._counter_raster is None:
                self._counter_raster = obs.stream_sample
        if packet:
            # Source admission can reject a packet without erasing its span.
            self._peer_spans.add((obs.stream_sample, obs.stream_sample
                                 + round(max(obs.duration_s, obs.extent_s or 0)*self.fs)))
        if (self.breakin == 'stock' and (self.state in ISS_TURN or self._counter_raster is not None
                or self.peer_watch is not None
                and reg.peer_watch_generation == self.peer_watch.generation)
                and obs.kind in (Kind.LONG, Kind.CHIRP)
                and (obs.placed or obs.form == 'normal-long')
                and not obs.weak and not obs.unexpected
                and reg.outcome not in (Registered.EXPIRED, Registered.CONTRADICTED)):
            # Rule 1 / K4MSU-40 12-17 45.359: a long's training
            # protects its receive span while its CRC is still being read.
            self._peer_spans.add((obs.stream_sample, obs.stream_sample+round(3.340*self.fs)))
        if (checked and self._probe_short_next and self._probe_short_answer is not None
                and obs.stream_sample > self._probe_short_answer[0]
                and (obs.kind, obs.stream_sample) not in self._probe_short_seen):
            self._probe_short_seen.add((obs.kind, obs.stream_sample))
            self._probe_short_next -= 1
            self.link_events.append(dict(event='row17-probe-next', at=obs.stream_sample,
                                          **self._probe_fields(obs)))
        if (checked or packet) and self._deferred is not None:
            sample, pending = self._deferred
            continued = (self._slot_hold is not None and self._slot_hold.kind == Kind.WORD
                         and self._slot_hold.stream_sample > sample
                         and obs.word == 'Y27' and obs.extent_s is not None and obs.extent_s > .50)
            if (pending.get('counter_reply') and obs.stream_sample > sample + self.fs//10
                    and (packet or continued)):
                # Rows 13/28: WS8EOC 19:02Z continued at 17.860 after our
                # 17.535 X27. The old counter no longer grants our 18.785 body.
                self._cancel_deferred('peer resumed sending')
        if reg.outcome not in (Registered.EXPIRED, Registered.CONTRADICTED):
            self.peer_emitted(obs.stream_sample)
        if obs.kind != Kind.WORD and not obs.provisional and reg.outcome != Registered.EXPIRED:
            read = obs.frame is not None or obs.kind == Kind.SHORT and obs.value is not None
            if (read and self._announcement is not None
                    and obs.stream_sample > self._announcement.stream_sample):
                self._announcement = None
            last = self._peer_heard
            if last is None or obs.stream_sample > last[0] + self.fs//10:
                self._peer_heard = obs.stream_sample, read
            elif abs(obs.stream_sample - last[0]) <= self.fs//10:
                self._peer_heard = last[0], read or last[1]
            # A checked fill under a standing request has no source to admit.
            # The watch can lose its publication slot without losing the offer.
            if (checked and packet and self.breakin == 'stock' and self._offer_unanswered is not None
                    and self.state in (State.IRS_ANSWER, State.IRS_BREAKIN)
                    and obs.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                    and obs.stream_sample > self._offer_unanswered
                    and empty_turn(obs.frame.status, obs.frame.data)):
                self._offer_unanswered = obs.stream_sample
        if (obs.kind != Kind.WORD and reg.outcome != Registered.EXPIRED
                and self._held_v27_pending is not None
                and obs.stream_sample > min(
                    self._held_v27_pending.response.observation.stream_sample,
                    self._held_v27_run[-1] if self._held_v27_run
                    else self._held_v27_pending.answer.stream_sample)):
            # Even an unread crossing packet invalidates the saved word's
            # response context; it must never withdraw incumbent protection.
            self._held_v27_pending = None
            self._held_v27_run.clear()
        self._revalidate_control_request(reg)
        if (self.breakin == 'stock' and self._held_v27_run and reg.replaced is not None
                and any(abs(reg.replaced.stream_sample - onset) < self.fs//10
                        for onset in self._held_v27_run)
                and not self._control_v27_qualifies(reg)):
            # A refinement can retract a credited word before ordinary receive
            # handling rejects it. The next V27 must start a fresh run.
            self._held_v27_run.clear()
        if (self._v27_run is not None and obs.kind != Kind.WORD and not obs.provisional
                and reg.outcome != Registered.EXPIRED and obs.stream_sample > self._v27_run):
            self._v27_run = None
        ctx = self.close_context
        if (ctx is not None and self.state == State.IRS_ANSWER and not ctx.resumed
                and (ctx.grant_at or ctx.receive_at) is not None
                and obs.kind in DATA_KINDS and not obs.provisional
                and not obs.weak and not obs.unexpected
                and reg.outcome != Registered.EXPIRED
                and obs.stream_sample > (ctx.grant_at or ctx.receive_at)):
            ctx.peer_at = max(obs.stream_sample, ctx.peer_at or obs.stream_sample)
        if (self._held_v27_run and obs.kind != Kind.WORD
                and reg.outcome != Registered.EXPIRED
                and obs.stream_sample > self._held_v27_run[-1]):
            self._held_v27_run = []
        if (self._next is not None and obs.kind in DATA_KINDS
                and reg.outcome not in (Registered.EXPIRED, Registered.CONTRADICTED,
                                        Registered.DUPLICATE)
                and self._overtaken(self._next, obs)):
            # Review 1107: the proposal was placed before this packet was seen.
            self._withdrawn, self._next = self._next, None
        watched = reg.peer_watch_generation is not None
        qualified = watched and self._watch_qualifies(reg)
        phase = self.peer_phase
        ordinary_phase = (self.state in (State.IRS_ANSWER, State.IRS_YIELD, State.IRS_CLOSE)
                   and (self._receive_active or self._receive_epoch == 0)
                   and phase is not None and phase.generation == self._peer_generation
                   and phase.kind in (Kind.SHORT, Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                   and obs.stream_sample >= phase.onset
                   and abs(obs.stream_sample-phase.onset
                           -round((obs.stream_sample-phase.onset)/phase.cycle)*phase.cycle)
                   <= round(.035*self.fs))
        primary = (ordinary_phase and reg.primary_packet_due is not None
                   and abs(obs.stream_sample-reg.primary_packet_due) <= round(.035*self.fs))
        journal = self.adapter._delivery_journal
        completing_source = (ordinary_phase and self.app_done and not self._closing_failure
                             and journal is not None and journal['done'] and obs.frame is not None
                             and obs.kind in (Kind.LONG, Kind.CHIRP)
                             and reg.outcome in (Registered.NEW, Registered.CONFIRMED, Registered.ENRICHED)
                             and journal['token'] == ('accept', obs.frame.status.byte, obs.frame.data)
                             and not obs.provisional and not obs.weak and not obs.unexpected)
        # The receiver can still read on a watch the machine has retired; a
        # short on the ordinary phase is then answered as any other (K4MSU-80
        # 12-11 04:26Z v60 at 79.759, decoded and left unanswered).
        if (watched and not qualified and not primary and not completing_source
                and not (obs.kind == Kind.SHORT and ordinary_phase and self.peer_watch is None)):
            return
        saved = None
        self._watch_recovery = False
        if qualified and not primary:
            # Stage IRS only around existing source admission. The adapter owns
            # external callback journaling; never restore or replace that journal.
            # Snapshot turn-owned values, never the host/outbox or callback journal.
            # Containers restore in place so accepted context/proposal identities survive.
            saved = {name: value for name, value in vars(self).items()
                     if name not in ('adapter', 'outbox')}
            containers = {}
            def retain(value):
                if isinstance(value, (dict, set, list)) and id(value) not in containers:
                    containers[id(value)] = value, value.copy()
                    for item in (value.values() if isinstance(value, dict) else value):
                        retain(item)
                elif isinstance(value, tuple):
                    for item in value:
                        retain(item)
                elif isinstance(value, HeldAnswer):
                    retain(value.context)
            for value in saved.values():
                retain(value)
            close = self.close_context
            close_values = vars(close).copy() if close is not None else None
            self._watch_admitted = False
            self._watch_recovery = (self.state in (State.ISS_GRANT, State.IRS_BREAKIN)
                or self._next is not None and self._next.state in (State.ISS_GRANT, State.IRS_BREAKIN))
            self._recover_peer_turn()
            # A checked robust control has no source transaction to admit.
            # Its answer still ends our unresolved request on the peer grid.
            self._watch_admitted = obs.kind == Kind.SHORT
        admit = ((lambda: self.sf8_eligible(obs))
                 if obs.kind == Kind.LONG and not obs.late_decode
                 and self.sf8_eligible is not None else None)
        try:
            with self.adapter.admission(admit):
                return self._observe(reg, now=now)
        except P4LateFrame:
            return
        finally:
            if (saved is not None and not self._watch_admitted and not self._closing_failure
                    and self.state != State.DOWN):
                completed = self.app_done and not saved['app_done']
                for value, original in containers.values():
                    if isinstance(value, list):
                        value[:] = original
                    else:
                        value.clear()
                        value.update(original)
                for name, value in saved.items():
                    setattr(self, name, value)
                if close is not None:
                    vars(close).update(close_values)
                if completed:
                    # Completion happened in staged IRS. Keep the exact source
                    # inputs under the existing journal, retire restored retry
                    # work, and never run finish_application twice against it.
                    self._recover_peer_turn()
                    self.app_done = True
                    self.revoke_peer_watch()
            self._watch_recovery = False

    _RESUME_EXIT = (
        *_LADDER_EXIT, '_announcement', '_counter_raster', '_data_ahead',
        'data_repeats', '_speculative', '_rollback_until', 'data_kind',
        'long_level', '_ladder', 'peer_phase', '_announced_phase', '_peer_consumed', '_peer_cycle')

    def _resume_announced(self, reg, now):
        """U27 behind our announcing short asks for the long it named, whatever
        word came before it. VE3KPG-80 12-24 05:40Z answered v61 of 585.604 with
        U27 at 586.528, behind a V27 that read weak, and again every 3.75 s from
        590.279: the receiver holds the long's raster and sends nothing else.

        V27 to the body before the short left its bytes owed (row 14), so they
        go out in the long under the number the short gave."""
        obs, rung = reg.observation, self._announcement
        if (self._ladder_exit is not None and '_announcement' in (self._ladder_exit[2] or ())
                and reg.replaced is not None and reg.replaced.stream_sample == self._ladder_exit[0]
                and obs.word == 'U27' and reg.outcome != Registered.EXPIRED):
            self._ladder_exit = None
            return True
        if (rung is None or obs.stream_sample <= rung.stream_sample or obs.weak or obs.unexpected
                or reg.outcome in (Registered.EXPIRED, Registered.DUPLICATE)):
            return False
        if obs.word != 'U27':
            if not obs.provisional and obs.kind == Kind.WORD:
                self._announcement = None
            return False
        behind = obs.stream_sample - rung.stream_sample - round(self.timing.theirs(Kind.SHORT)*self.fs)
        cycle = round(self.timing.period(Kind.LONG)*self.fs)
        if (not self.timing.in_window(behind - round(behind/cycle)*cycle, self.fs)
                or not self._bare_word(obs) or not self._on_peer_carrier(obs)
                or self.breakin != 'stock' or self._closing_failure or self.close_context is not None
                or not (self.state in (State.IRS_BREAKIN, State.IRS_ANSWER)
                        or self.state == State.ISS_DATA_ACK and self.last is rung)):
            return False
        at = rung.stream_sample + round(self.timing.cycle_s*self.fs)
        at += max(0, -(-(now + self.lead - at) // cycle))*cycle
        self.link_events.append(dict(event='turn', at=obs.stream_sample, word='U27',
                                     responds_to=rung.stream_sample))
        if obs.provisional:
            # As in _leave_on_provisional: a whole read that disagrees before the
            # key puts this back.
            self._ladder_exit = (obs.stream_sample, 'U27',
                                 {name: getattr(self, name) for name in self._RESUME_EXIT})
        self._watch_admitted = True
        self._turn_raster(now)
        self._counter_raster = None
        self._clear_ack_wait()
        self._speculative = {}
        self._rollback_until = None
        self._requeue()
        self._data_packet = self._data_ahead = None
        self.data_repeats = 0
        self.state = State.ISS_LADDER
        self._turn_body, self._turn_values = rung, (rung.value,)
        self._take_form(announced(rung.value))
        self._hear('U27')
        self._after_turn_ladder(at)
        self._announced = True
        if self.state == State.ISS_LADDER:
            self.state = State.ISS_DATA
        return True

    def _receive_y27(self, reg):
        obs = reg.observation
        if (self.breakin == 'stock' and self.close_context is None
                and self.state in (State.ISS_LADDER, State.ISS_DATA,
                                   State.ISS_DATA_ACK, State.ISS_HOLD)
                and not obs.provisional and not obs.unexpected
                and (not obs.weak or self._opening and obs.kind == Kind.WORD
                     and obs.word == 'Y27' and obs.extent_s is not None
                     and .50 < obs.extent_s <= .85)
                and reg.outcome in (Registered.NEW, Registered.CONFIRMED, Registered.ENRICHED)
                and (obs.kind == Kind.WORD and obs.word == 'Y27'
                     and (obs.extent_s is None or obs.extent_s > .50)
                     or obs.kind == Kind.BODY)
                and self.last is not None and self._in_answer_slot(obs.stream_sample, self.last)):
            # Rules 3/4, k0003 1456.911; KB5LZK 12-17 20.991:
            # confirmed Y27 owns the peer raster before the body is readable.
            opening = self._opening
            offered = self._offers_turn(self.last) or self._offer_taken(obs)
            # Rows 22/26, k0003 1488.061 -> 1489.910: Y27 to the empty
            # turn's normal offer is the request V27 grants, read or not.
            handed_back = self._handed_back()
            # WS8EOC 12-16 155.207: an unassociated body cannot take FQ.
            final = (self._request_takes(obs)
                     and (obs.kind == Kind.WORD or reg.responds_to == self.last.stream_sample
                          or self._body_ack(reg))
                     and self._lend_to_request(obs.stream_sample))
            self._requeue()
            self._data_packet = self._turn_body = self._data_ahead = None
            self._unread_body = self._ladder_exit = None
            self._retire_data_episode()
            self._speculative.clear()
            self._clear_ack_wait()
            self._next = None
            if opening:
                # Restore the configured data ladder when retiring v7/v38;
                # its opening rungs cannot leak into the BPQ counter's turn.
                self.ladder = self._payload_ladder
                self.index = 0
            self._opening = self._opening_wait = self._train_active = False
            self._opening_hold = None
            self._opening_unread_head = self._opening_breakin_head = None
            self._opening_answer_head = self._ladder_head_onset = None
            self._gateway_raster = self._gateway_listen = self._counter_raster = None
            if final:
                self._finish_data_turn(obs.stream_sample)
            else:
                self.state = State.IRS_ANSWER
                self._open_receive_epoch(obs.stream_sample)
            self._root_epoch[self._source_root(reg)] = self._receive_epoch
            if reg.responds_to in self._emission_epoch:
                self._emission_epoch[reg.responds_to] = self._receive_epoch
            self.pending[obs.stream_sample] = dict(accepted=False, text=False,
                # Row 22's offered packet retains the existing counter option;
                # rows 25/44 require V27 for a renewed request behind our ladder.
                turn_request=not opening and (handed_back or not offered), opening_body=opening,
                offered_head=not opening and offered and obs.kind == Kind.WORD)
            self.peer_phase = PeerPhase(obs.stream_sample, Kind.BODY,
                round(self.timing.period(self.last.kind)*self.fs), self._peer_generation,
                (Kind.WORD, obs.stream_sample, 'Y27'))
            # A request answering our long goes again on the long's cycle.
            self._peer_cycle = self.timing.period(self.last.kind)

    def _observe(self, reg, *, now=None):
        obs = reg.observation
        now = obs.stream_sample if now is None else now
        if self.state == State.DOWN:
            return
        if self._close_expired(now, obs):
            return
        if (self.close_context is not None and self.close_context.expired_at is not None
                and obs.stream_sample >= self.close_context.expired_at):
            return
        if self._train_expired(now, decision=False):
            return
        if reg.peer_watch_generation is None and not self._current_response(reg):
            return
        if self._resume_announced(reg, now):
            return
        self._receive_y27(reg)
        if self._request_loan is not None:
            self._read_request_reply(reg)
        if (self.breakin == 'stock' and self.state == State.IRS_ANSWER
                and self.peer_phase is not None and self.peer_phase.kind == Kind.BODY
                and not self._long_cycle_request()
                and obs.kind == Kind.WORD and obs.word == 'Y27'
                and not obs.provisional and not obs.weak and not obs.unexpected
                and (obs.extent_s is None or obs.extent_s > .50)
                and reg.outcome in (Registered.NEW, Registered.CONFIRMED, Registered.ENRICHED)
                and obs.stream_sample >= self.peer_phase.onset):
            # Rule 1 / WS8EOC 00:55Z 105.962: a renewed head
            # moves its unread BODY raster without declaring its unread field.
            self.peer_phase = replace(self.peer_phase, onset=obs.stream_sample,
                identity=(Kind.WORD, obs.stream_sample, 'Y27'))
            self.pending.setdefault(obs.stream_sample,
                dict(accepted=False, text=False))['unread_y27'] = True
        opening_context = self.pending.get(self._receive_boundary, {})
        opening_head = reg.replaced
        if (obs.kind == Kind.BODY and obs.frame is not None and opening_head is None
                and not (obs.provisional or obs.weak or obs.unexpected)
                and opening_context.get('opening_body') and reg.response_owner is not None
                and reg.response_generation is not None
                and self.last is not None and reg.responds_to == self.last.stream_sample):
            # A registered BODY enriches its head without reg.replaced. The
            # current-response proof above still binds the receiver's refined
            # head to our opening: K4MSU 22:20Z, 1008557 -> 1008555. Its CRC
            # read at 1048329 precedes the 1050679 decision; it is not unread.
            refined = reg.response_owner._classification(obs.stream_sample)
            if (refined is not None and refined.kind == Kind.WORD and refined.word == 'Y27'
                    and not (refined.provisional or refined.weak or refined.unexpected)
                    and refined.stream_sample == obs.stream_sample):
                opening_head = opening_context.get('word')
        if (obs.kind == Kind.BODY and opening_head is not None
                and opening_head.stream_sample == self._receive_boundary
                and opening_context.get('opening_body')
                and abs(obs.stream_sample-self._receive_boundary) <= round(.035*self.fs)):
            # Rule 1 / KB5LZK 14:33Z: the refined body onset owns
            # the confirmed Y27's receive boundary and answer coordinate.
            self._receive_boundary = obs.stream_sample
        if (self._peer_grant_request is not None and obs.kind == Kind.WORD
                and obs.word == 'Y27' and not obs.provisional and not obs.weak
                and not obs.unexpected
                and reg.outcome not in (Registered.EXPIRED, Registered.CONTRADICTED)):
            # Rows 22/26: the repeated request owns the refused grant's raster.
            self._peer_grant_request = obs.stream_sample
        if obs.kind != Kind.LONG and self.chirp_follows(obs):
            return
        if (self._long_peer_open() and obs.kind == Kind.BODY and obs.frame is not None
                and empty_turn(obs.frame.status, obs.frame.data)
                and (obs.provisional or obs.weak or obs.unexpected
                     or reg.outcome not in (Registered.NEW, Registered.CONFIRMED, Registered.ENRICHED))):
            return
        if (self.state == State.IRS_ANSWER
                and obs.kind in DATA_KINDS
                and not obs.weak and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.ENRICHED,
                                    Registered.CONFIRMED, Registered.CONTRADICTED)
                and self._next is not None
                and not self._next.current_slot_accepted
                and self._next.stream_sample != self.answer_at(obs.stream_sample, obs.kind)):
            self._next = None
        peer_packet = self.breakin == 'stock' and (self.state in ISS_TURN
            or self.state == State.IRS_BREAKIN and self._counter_raster is not None) and (
            obs.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP) and obs.frame is not None
            or obs.kind == Kind.SHORT and obs.placed and obs.header in ('A', 'B')
            and obs.value is not None and 0 <= obs.value < 64 and obs.value != 37)
        peer_packet = (peer_packet and self.last is not None
                       and obs.stream_sample+round(obs.duration_s*self.fs) > self.last.stream_sample)
        # Rule 1 / K4MSU-40 12-17 14:27Z: c1/0x41, c2/0x02 and
        # c3/0x43 remain the peer's sending turn, including beside our ISS words.
        retake = ((peer_packet or self._gateway_listen is not None
                   and abs(obs.stream_sample - self._gateway_listen) <= round(.035*self.fs))
                  and (peer_packet or obs.frame is not None)
                  and not obs.provisional and not obs.weak and not obs.unexpected
                  and reg.outcome in (Registered.NEW, Registered.CONFIRMED,
                                      Registered.ENRICHED))
        if retake:
            new_receive_turn = self.state in ISS_TURN or self._gateway_listen is not None
            self._counter_raster = None
            self._requeue()
            self._clear_ack_wait()
            self._data_packet = None
            self._next = None
            self.state = State.IRS_ANSWER
            self._gateway_raster = self._gateway_listen = None
            self._gateway_first_data = False
            self._retake_reply_onset = obs.stream_sample
            # Rows 22/28: requesting never ended the IRS receive turn.
            if new_receive_turn:
                self._open_receive_epoch(obs.stream_sample)
                self._root_epoch[self._source_root(reg)] = self._receive_epoch
        source = (obs.kind == Kind.CHIRP or obs.kind == Kind.BODY
                  and (obs.frame is None or bool(source_payload(obs.frame.status, obs.frame.data))))
        if source:
            status = obs.frame.status if obs.frame is not None else None
            supported = status is not None and readable_source(status, obs.frame.data)
            handoff = (self._handoff_ticket is not None and obs.kind == Kind.BODY
                       and supported and status.protocol in (0, 2)
                       and bool(source_payload(obs.frame.status, obs.frame.data))
                       and reg.responds_to == self._handoff_ticket)
            accepted, root = self._accept_source(reg, handoff=handoff, retake=retake)
            if not accepted:
                if (obs.kind in (Kind.BODY, Kind.CHIRP) and obs.frame is None
                        and not obs.weak and not obs.unexpected
                        and reg.outcome in (Registered.NEW, Registered.ENRICHED,
                                            Registered.CONFIRMED, Registered.CONTRADICTED)):
                    self.pending.setdefault(obs.stream_sample,
                        {'word': None, 'accepted': False, 'text': False})['body'] = obs
                    if not obs.provisional:
                        self.link_events.append(dict(event=f'{obs.kind}-data-unread', at=obs.stream_sample))
                return
            initial = (obs.kind == Kind.BODY and supported and not self._receive_active
                       and self._receive_epoch == 0)
            if handoff:
                # A handoff ticket cannot retire unresolved
                # source (WS8EOC-80 12-11 06:02Z; byte-ledger gate).
                self._close_receive_epoch('peer handoff', preserve_source=True)
                self._open_receive_epoch(obs.stream_sample)
                self._root_epoch[root] = self._receive_epoch
                self._handoff_root = root
            elif initial:
                counter_reply = self._counter_reply(reg)
                self._open_receive_epoch(obs.stream_sample)
                self._root_epoch[root] = self._receive_epoch
                if counter_reply:
                    # Row 28: the first checked BODY opens reception;
                    # its keyed request still owns this counter's reply.
                    self._emission_epoch[reg.responds_to] = self._receive_epoch
            elif (self.close_context is not None and self.state == State.ISS_CLOSE
                  and supported and obs.frame is not None
                  and source_payload(obs.frame.status, obs.frame.data) and not self._receive_active):
                self._open_receive_epoch(obs.stream_sample)
                self._root_epoch[root] = self._receive_epoch
            if supported:
                self._accepted_roots.add(root)
                self._last_source_onset = obs.stream_sample
        elif (obs.kind in (Kind.NORMAL, Kind.LONG) and obs.frame is not None
              and not obs.provisional and not obs.weak and not obs.unexpected):
            self._last_source_onset = max(obs.stream_sample, self._last_source_onset or obs.stream_sample)
        key = (obs.stream_sample, obs.kind, reg.outcome, obs.extent_s)
        if not source and key in self._seen:
            return
        if not source and reg.replaced and reg.replaced.stream_sample in self._expired_acks:
            return
        self._seen.add(key)
        if reg.replaced is not None:
            self._train_heads.pop(reg.replaced.stream_sample, None)
        if (self.train_policy == 'passive' and obs.kind == Kind.WORD
                and obs.provisional and not obs.weak and not obs.unexpected
                and obs.word in ('T27', 'W27', 'Z27', 'Y27')
                and reg.responds_to == self._train_root):
            self._train_heads[obs.stream_sample] = obs.stream_sample + round(.300*self.fs)
        if (self._opening_wait and obs.kind == Kind.BODY and obs.frame is not None
                and not obs.provisional and not obs.weak and not obs.unexpected
                and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)):
            self._opening_wait = False
        if (self._train_active and obs.kind == Kind.BODY and obs.frame is not None
                and not obs.provisional and not obs.weak and not obs.unexpected
                and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)):
            self._train_active = False
        if obs.frame is None or obs.kind not in DATA_KINDS:
            self._record_peer_phase(reg, now)
        self.events.append(reg)
        self._observe_registered(reg, now)
        if (obs.kind == Kind.SHORT and self._next is not None
                and self._next.kind == Kind.WORD
                and self._next.responds_to == obs.stream_sample):
            if (reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED)
                    and not obs.provisional and not obs.weak and not obs.unexpected):
                self._next = self._hold_control(reg, self._next)

    def _observe_registered(self, reg, now):
        obs = reg.observation
        self._answering = reg.responds_to
        if self.state == State.ISS_CLOSE and obs.kind == Kind.WORD:
            self._read_close_take(reg)
        if (obs.kind == Kind.SHORT and obs.value in (29, 37)
                and (obs.placed or self.state == State.IRS_CLOSE)
                and not obs.provisional and not obs.weak and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED,
                                    Registered.CONTRADICTED)
                and (self._receive_boundary is None or obs.stream_sample >= self._receive_boundary)
                and (self.peer_phase is None or obs.stream_sample >= self.peer_phase.onset)
                and (self.state in (State.IRS_ANSWER, State.IRS_YIELD,
                                    State.IRS_BREAKIN, State.IRS_CLOSE)
                     or self.state == State.ISS_CLOSE and self.operator_close_requested is not None
                     and reg.responds_to is None)):
            # Rows 50/51: S2 120.230 v29 draws X27, then 121.480
            # v37 draws V27. VE3KPG-40 12-18 313.959667 starts directly
            # with v37; neither an earlier 0x20 nor v29 is required.
            self._take_peer_close(obs)
            return
        if (obs.kind == Kind.WORD and not obs.provisional and not obs.weak
                and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED,
                                    Registered.CONTRADICTED)
                and self._body_ack(reg) and self._data_refused(obs.word, reg.responds_to)):
            # Record the refused source boundary before a keyed lower cut
            # returns its tail to the queue. Recuts take no byte credit.
            self._refused_data_end = max(self._refused_data_end,
                self.outbox.arq.tx_acked_bytes + len(self.outbox.inflight))
            if self._empty_offer(self._data_packet):
                self._refused_offer = reg.responds_to
        if self._settle_unread_body(reg, now):
            return
        if self._ladder_exit is not None:
            self._settle_ladder_exit(reg)
        if self._data_ahead is not None and self._settle_data_ahead(reg, now):
            return
        self._follow_run_cadence(reg)
        root = self._observation_roots.get(id(obs), (obs, (obs.kind, obs.stream_sample)))[1]
        if (self.close_context is not None and reg.replaced is not None
                and reg.outcome in (Registered.EXPIRED, Registered.CONTRADICTED)
                and reg.replaced.stream_sample == self.close_context.first_request):
            self.close_context.first_request = None
            self.close_context.last_request = None
            self._close_candidates.pop(reg.replaced.stream_sample, None)
        close_request = self._close_request(reg)
        if close_request and self._next is not None and self._next.state == State.ISS_CLOSE:
            self._next = None
        if (self.state == State.ISS_LADDER and obs.kind == Kind.SHORT and not obs.provisional
                and self.last is not None and self.last.kind == Kind.SHORT
                and reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED)
                and not obs.weak and not obs.unexpected
                and not self._in_answer_slot(obs.stream_sample, self.last)
                and obs.stream_sample > self.last.stream_sample + round(self.timing.period(Kind.SHORT)*self.fs)):
            # A rung on the peer's own raster, clear of our rung's answer
            # slot, says the peer holds the turn: we receive and answer it
            # (turn table rows 38, 44; WS8EOC-40 12-12 21:11Z keyed v13/B from
            # 17.260 to past 58 while our ladder keyed nothing).
            self._requeue()
            self._ladder_head_onset = None
            self._recover_peer_turn()
        closing = (obs.kind == Kind.SHORT and not obs.provisional and obs.value == 37
                   and self.state in (State.ISS_DATA, State.ISS_DATA_ACK))
        if ((self.state == State.ISS_LADDER and obs.kind == Kind.SHORT
                and self.last is not None and self.last.kind == Kind.SHORT or closing)
                and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)
                and not obs.weak and not obs.unexpected
                and self._in_answer_slot(obs.stream_sample, self.last)):
            # A robust short where our packet's word was due: nothing of ours
            # keys into it. v37 closes in every sending state: it draws V27 at
            # +0.925 and the link ends (k0003 1540.461, w0913 524.336, k0006
            # 1626.136, S1 115.480, S2 121.480, S5b 36.920). No tape shows a
            # sender answering any other short in that slot.
            if self.state == State.ISS_LADDER:
                self._ladder_head_onset = obs.stream_sample
            if not obs.provisional and obs.value == 37:
                self._take_peer_close(obs)
            return
        if self.state == State.ISS_LADDER and obs.kind == Kind.WORD:
            target = self._emissions.get(reg.responds_to)
            if target is not None and target.kind == Kind.SHORT:
                if not obs.provisional:
                    reliable = (not obs.weak and not obs.unexpected
                                and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)
                                # The ladder may be left, and emptied, while its
                                # last rung's answer is still being confirmed.
                                and target.value == self.last.value)
                    verdict = ('ambiguous' if not reliable or obs.word is None
                               else 'ack' if self._ack(obs)
                               else 'refused' if obs.word == 'Z27' else 'repeat')
                    self.link_events.append(dict(event='IssAck', at=obs.stream_sample,
                                                 responds_to=reg.responds_to, word=obs.word,
                                                 heard=self._heard_before(), verdict=verdict))
                if reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE):
                    if target is self.last:
                        if obs.word in (None, 'BREAKIN', 'Y27'):
                            self._ladder_head_onset = obs.stream_sample
                        else:
                            self._ladder_head_onset = None
                    if (not obs.provisional and obs.word in p4words.STEPS and not obs.unexpected
                            and self.last is not None and target.value == self.last.value
                            # Rule 3 / audit 1, WS8EOC 15:09Z: only a
                            # changed taking word forgives a rung's copies.
                            and not obs.weak and self._ack(obs)
                            and (self._ladder_answered is None
                                 or target.stream_sample > self._ladder_answered)):
                        self._ladder_answered = target.stream_sample
                        later = sum(e.kind == Kind.SHORT and e.stream_sample > target.stream_sample
                                    for e in self._emissions.values())
                        self.repeats = min(self.repeats, max(0, later - 1))
                if (obs.provisional and obs.word in (None, 'BREAKIN')
                        and reg.outcome != Registered.EXPIRED):
                    return
        if (not obs.provisional and not obs.weak and not obs.unexpected
                and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)
                and obs.stream_sample > self._peer_word_at):
            target = self._emissions.get(reg.responds_to)
            answer = (obs.kind == Kind.WORD and obs.word in p4words.STEPS
                      and target is not None
                      and self._in_answer_slot(obs.stream_sample, target))
            if answer:
                if obs.word == 'Y27':
                    # Rows 22/43: a request owes its body/grant decision.
                    self.exhausted_hold = None
                    ctx = self.close_context
                    if (self.state == State.ISS_CLOSE and ctx is not None
                            and ctx.emission in (None, target.stream_sample)
                            and self.last is not None
                            and target.stream_sample == self.last.stream_sample
                            and (obs.extent_s is None or obs.extent_s > .50)
                            and (self._next is None and ctx.emission is not None
                                 or self._next is not None
                                 and self._next.state == State.ISS_CLOSE)):
                        ctx.head_at = obs.stream_sample
                        if self._next is not None:
                            self._next = replace(self._next, stream_sample=self.next_raster(now))
                if obs.word != 'V27':
                    self._clear_held_word_yield()
                self._peer_word, self._peer_word_at = obs.word, obs.stream_sample
                if obs.word != 'Y27':
                    self._hear(obs.word)
                if self._copy_of_last(target) and (obs.word == 'Y27' or self._advances(obs.word)):
                    # Rule 3; row 43: a request reads the packet it answers.
                    self._taken_at = self.last.stream_sample
                    self._took_number(target)
                    if obs.word != 'Y27' and target.state in ISS_TURN:
                        self._received_at = target.stream_sample
                elif obs.word != 'Y27':
                    self._answers[target.stream_sample] = (
                        None if self._advances(obs.word) else obs.word)
                if (self._refused_offer is not None and obs.word != 'Z27'
                        and reg.responds_to > self._refused_offer):
                    # Rule 3: a changed word to a later key ends the refusal.
                    self._refused_offer = None
                if self.state == State.ISS_CLOSE:
                    if obs.word != 'V27':
                        self._close_held_v27 = False
                    # 2028: the gateway held V27 through 0x20 and both v37s,
                    # then resumed with Y27 bodies after our teardown.
                    final = 'X27' if self._close_taken == 'V27' else 'V27'
                    if (obs.word == final and not self._close_held_v27
                            and target.kind == Kind.SHORT and target.value == 37):
                        self.link_down('close acknowledged')
                        return
                    # Rules 2/3: a word that takes nothing refuses the close.
                    if obs.word != 'Y27' and not (
                            obs.word in ('X27', self._close_taken) and self._opens_close(target)):
                        self._close_refusals += 1
            elif obs.frame is not None:
                # Rows 22/28: a peer body belongs to ordinary turn handling.
                self.exhausted_hold = None
                self._clear_held_word_yield()
                self._retire_data_episode()
                self._refused_offer = None
                self._peer_word, self._peer_word_at = None, obs.stream_sample
                self._close_held_v27 = False
            elif (self.state == State.ISS_CLOSE and obs.kind == Kind.WORD
                  and obs.word in p4words.STEPS and obs.word not in ('V27', 'Y27')):
                self._close_refusals += 1
        if not obs.provisional and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE):
            announces = obs.kind == Kind.SHORT and obs.value is not None and obs.value >= 48
            if (obs.kind == Kind.SHORT and obs.value is not None and not obs.weak
                    and not obs.unexpected and self.state == State.IRS_ANSWER):
                self.adapter.peer_short(short_counter(obs.value), self._source_root(reg)[1],
                                        repeat=obs.header == 'B')
                self._body_in_ladder = self._read_after_body is None
            if obs.frame is not None or obs.kind == Kind.SHORT and obs.value is not None and not announces:
                self._unsupported_copies.clear()
                self._unsupported_control = None
            elif (announces and not obs.weak and not obs.unexpected
                  and not any(abs(obs.stream_sample-at) < self.fs//10
                              for at in self._unsupported_copies)):
                if self._unsupported_control != obs.value:
                    self._unsupported_copies.clear()
                    self._unsupported_control = obs.value
                self._unsupported_copies.append(obs.stream_sample)
                self.link_events.append(dict(event='peer-control-no-progress',
                                             at=obs.stream_sample, value=obs.value,
                                             header=obs.header, copies=len(self._unsupported_copies)))
        for sample, pending in list(self.pending.items()):
            incoming = pending.get('body')
            if (pending.get('accepted') and incoming is not None
                    and sample not in self._decided
                    and self._past(now, self.answer_at(sample, incoming.kind))):
                self._defer(sample, pending, self.answer_at(sample, incoming.kind))
        if self._repeat_of_deferred(reg, now):
            if obs.frame is not None:
                # Its held answer already owns this committed source. Do not
                # re-enter parsing or replace the accepted SourceResult.
                eligible = (obs.kind != Kind.LONG
                            or obs.late_decode or self.sf8_eligible is None or self.sf8_eligible(obs))
                if reg.peer_watch_generation is not None:
                    if (self.adapter._delivery_journal is not None
                            or self.adapter._admit is not None and not self.adapter._admit()):
                        raise P4LateFrame
                if eligible:
                    self._watch_admitted = True
                    self._record_peer_phase(reg, now)
            for sample in (obs.stream_sample, reg.replaced and reg.replaced.stream_sample):
                if sample is not None:
                    self._decided.add(sample)
                    self.pending.pop(sample, None)
            return
        qualifying = self._body_ack(reg)
        target = self._emissions.get(reg.responds_to)
        if (obs.kind == Kind.WORD and not obs.provisional and obs.weak
                and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)
                and self._current_response(reg) and self._data_packet is not None
                and target is not None and target.kind in (Kind.LONG, Kind.CHIRP)
                and target.stream_sample < self._data_packet.stream_sample
                and target.payload != self.outbox.inflight and obs.word in p4words.STEPS):
            # Rule 3 / 2b249479, 949ba5b8: a weak answer to a retired
            # long copy cannot later take its unread successor as a changed
            # word. It supplies no byte credit; no stock late-word tape exists.
            self._data_uncertain_words.add(obs.word)
        # Wrong policy words leave the ordinary data retry budget in force.
        # An admitted held seed is close provenance, never delivery credit or
        # an extra refusal. Own identical retry keys change peer generation but
        # not this immutable data/outbox episode. Fresh responses still pass
        # _current_response and _body_ack independently on every observation.
        if (qualifying and self._word_yield and self._data_episode is not None
                and self._data_episode.matches(self._data_packet)
                and reg.responds_to >= self._data_episode.first_key
                and self._data_packet.kind != Kind.CHIRP
                and obs.word == 'V27' and not self._data_ack(obs)
                and not obs.provisional and not obs.weak and not obs.unexpected
                and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)):
            self._held_word_yield = HeldWordYield(
                self._data_episode, obs.stream_sample, reg.responds_to,
                reg.response_generation)
        # Rows 11/12: the untaped SL6 W27 refusal policy takes no bytes.
        refused = self._data_refused(obs.word, reg.responds_to)
        if qualifying and obs.kind == Kind.WORD and not obs.provisional:
            reliable = (not obs.weak and not obs.unexpected
                        and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE))
            taken = (reliable and reg.outcome != Registered.CONTRADICTED
                     and self._request_takes(obs) and self._in_answer_slot(obs.stream_sample, target))
            verdict = ('ambiguous' if not reliable or obs.word not in p4words.STEPS
                       else 'refused' if refused
                       else 'held' if taken else 'ack' if self._data_ack(obs)
                       else 'repeat')
            self.link_events.append(dict(event='IssAck', at=obs.stream_sample,
                                         responds_to=reg.responds_to, word=obs.word,
                                         heard=self._heard_before(), verdict=verdict))
            if taken and self._lend_to_request(obs.stream_sample):
                self._finish_data_turn(obs.stream_sample)
        if (qualifying and refused and not obs.provisional and not obs.weak
                and not obs.unexpected and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)):
            self._data_refusals.setdefault(reg.responds_to, obs.word)
            trial_rejected = self._trial_success is not None and obs.word in ('X27', 'V27')
            self._trial_success = None
            long = self._data_packet.kind == Kind.LONG
            if self._step_down(self.next_raster(now), refused=obs.word == 'Z27'):
                self._cut_word = obs.word if long else None
                return
            if trial_rejected:
                # Inference: with no lower form for the trial packet,
                # refusal still cannot retire the outstanding source.
                self._repeat(now, heard=obs.word)
                return
            # Rows 7/11/22/34/46, WS8EOC-80 05:24Z: lowest-form
            # refusals leave the packet owed and peer requests serviceable.
            # No stock exhaustion tape supports a two-Z27 close.
        if obs.word == 'Y27':
            self.weak_ack = None
        if (self.breakin == 'stock' and self.sends_data
                and self.state in (State.ISS_GRANT, State.ISS_HOLD, State.IRS_BREAKIN)
                and not self._bytes_waiting() and not self._closing_failure
                and self.close_context is None and not self._handed_back()
                and self._empty_body_granted(reg)):
            # Rows 18/26: k0003's empty counter at 1481.811 takes V27
            # at 1482.737, then keys v13/A at 1483.060 and the idle ladder.
            body = self._emissions[reg.responds_to]
            if self._data_packet is not None and self._data_packet.purpose == 'fill':
                self._data_packet = None
                self.data_repeats = 0
            if obs.provisional:
                self._speculative[obs.stream_sample] = (self.state, self.index, self.repeats)
            self.link_events.append(dict(event='turn', at=obs.stream_sample,
                                         word=obs.word, responds_to=reg.responds_to))
            self._begin_data_turn(self._turn_raster(now), grant_word='V27', offered_body=body)
            return
        if obs.kind == Kind.WORD and not obs.provisional and self._data_packet is not None:
            accepted = self._data_ack(obs)
            if not accepted or reg.outcome == Registered.EXPIRED:
                self.weak_ack = None
            elif obs.weak and qualifying:
                if obs.stream_sample in self._weak_seen:
                    return
                self._weak_seen.add(obs.stream_sample)
                self._clear_ack_wait()
                speculation = (self._speculative.pop(reg.replaced.stream_sample, None)
                               if reg.replaced is not None else None)
                if speculation is not None:
                    self.state, self.index, self.repeats = speculation
                # A repeat committed on time already holds the slot the read
                # rolled past; the copy's own answer settles the pair.
                repeat_keyed = (reg.answered is not None and self.last is not None
                                and self.last.stream_sample == reg.answered and self.last.repeat
                                and self.last.payload == self._data_packet.payload)
                if reg.answered is not None and not repeat_keyed:
                    self.weak_ack = None
                    if speculation is None:
                        self.state = State.ISS_DATA_ACK
                    # Rule 1: 2b249479/949ba5b8's keyed LONG still owns
                    # its 3.750 s raster after a late old-word confirmation.
                    # No stock tape covers this rollback.
                    at = self._own_slot(max(reg.answered + 1, now + self.lead))
                    self._rollback_until = at
                    self._retry_data(at)
                    return
                # An on-time repeat is a copy of the key before it.
                copy = self._emissions[reg.responds_to]
                retry_of = (copy.retry_of if copy.retry_of is not None or not copy.repeat
                            else max((at for at in self._emissions if at < copy.stream_sample),
                                     default=None))
                pair = (self.weak_pairs and self._data_packet.kind == Kind.BODY
                        and self.weak_ack is not None and retry_of == self.weak_ack)
                if not pair:
                    self.weak_ack = reg.responds_to if self._data_packet.kind == Kind.BODY else None
                    # A speculative short not yet keyed holds the slot the repeat takes.
                    self._retry_data(self._next.stream_sample
                                     if speculation is not None and self._next is not None
                                     else self.next_raster(now))
                    return
                obs = replace(obs, weak=False)
            elif not qualifying:
                # Rows 26/46 / WS8EOC-80 12-18 16:45Z: an unanswered counter
                # body's byte loan does not hide the receiver's V27 run.
                if self.state == State.IRS_BREAKIN and self._counter_raster is not None:
                    self._standing_v27_turn(reg, now)
                return
        if (obs.kind == Kind.WORD and not obs.provisional and not obs.weak
                and not obs.unexpected and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)
                and reg.responds_to == self._train_root and obs.word in ('T27', 'W27', 'Z27')
                and (reg.response_slot == 0 or self._train_active)):
            if (self.train_policy == 'passive' and self._train_root is not None
                    and self.last is not None and self.last.stream_sample == self._train_root
                    and self.state in (State.ISS_LADDER, State.ISS_DATA, State.ISS_DATA_ACK)):
                if (self._opening and self.last.value == 38 and obs.word == 'Z27'):
                    self._opening_wait = True
                elif (self._opening and self.last.value == 7
                      or self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                      and self._data_packet is not None and self._data_packet.kind == Kind.BODY
                      and self._data_packet.status == 0 and self._first_data
                      and self._train_initial_data and not self._word_yield):
                    self._train_active = True
                if ((self._train_active or self._opening_wait)
                        and not (self._opening_wait and self._opening_repeat)):
                    self._next = None
        # A refinement can move the lock by a few samples. Carry the pending
        # decision across that refinement instead of inventing another packet.
        if reg.replaced and reg.replaced.stream_sample in self.pending:
            pending = self.pending.pop(reg.replaced.stream_sample)
            self.pending[obs.stream_sample] = pending
            if reg.replaced.stream_sample in self._decided:
                self._decided.remove(reg.replaced.stream_sample)
                self._decided.add(obs.stream_sample)
            if reg.replaced.stream_sample in self._dropped:
                self._dropped.remove(reg.replaced.stream_sample)
                self._dropped.add(obs.stream_sample)
        if (self.state == State.ISS_LADDER and self._opening and self.first_body
                and obs.kind == Kind.WORD and obs.word == 'Y27'
                and obs.extent_s is not None and obs.extent_s > .85
                and not obs.provisional and not obs.weak and not obs.unexpected
                and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)):
            self.pending.setdefault(obs.stream_sample,
                {'accepted': False, 'text': False})['opening_span'] = obs
            if (self._next is not None and obs.stream_sample <= self._next.stream_sample
                    < obs.stream_sample + round(obs.extent_s * self.fs)):
                self._withdrawn, self._next = self._next, None
        if reg.outcome == Registered.EXTENDED:
            # WS8EOC 15:38Z: a chirp peer's V27 grant is measured only once the
            # confirmed word is extended, 0.945 s after our Y27.
            if (self.state == State.IRS_BREAKIN and not reg.observation.unexpected
                    and self._breakin_granted(reg)):
                self._take_breakin_turn(reg, now)
                return
            if (self._opening_unread_head is not None and obs.word == 'Y27'
                    and obs.extent_s is not None
                    and abs(obs.stream_sample - self._opening_unread_head) < self.fs//10):
                self._opening_unread_head = None
            if (self._opening_answer_head is not None and obs.word == 'Y27'
                    and obs.extent_s is not None
                    and abs(obs.stream_sample - self._opening_answer_head) < self.fs//10
                    and not .50 < obs.extent_s <= .85):
                self._opening_answer_head = None
            if (self._opening_breakin_head is not None and obs.word == 'Y27'
                    and obs.extent_s is not None
                    and abs(obs.stream_sample - self._opening_breakin_head) < self.fs//10):
                if (self._repeating_opening_breakin()
                        and not obs.provisional and not obs.weak and not obs.unexpected
                        and .50 < obs.extent_s <= .85):
                    self._opening_answer_head = obs.stream_sample
                self._opening_breakin_head = None
            if obs.stream_sample in self.pending:
                self.pending[obs.stream_sample]["word"] = obs
            return
        resolution = reg.outcome in (
            Registered.CONFIRMED,
            Registered.CONTRADICTED,
            Registered.EXPIRED,
        )
        if (resolution and reg.replaced and self._handback_pending is not None
                and reg.replaced.stream_sample == self._handback_pending[0]):
            _, offer, repeats = self._handback_pending
            self._handback_pending = None
            self._clear_ack_wait()
            if (reg.outcome != Registered.EXPIRED and not obs.provisional
                    and not obs.weak and not obs.unexpected and obs.kind == Kind.WORD
                    and obs.word in ('V27', 'X27') and reg.responds_to == offer.stream_sample
                    and (obs.extent_s is None or obs.extent_s <= .50)):
                if obs.word == 'X27':
                    self._accept_handback(self.next_raster(now))
                self.link_events.append(dict(event='handback-seed' if obs.word == 'V27'
                                             else 'handback-accepted', at=obs.stream_sample))
                return
            # The speculative idle conveyed no bytes or counter acceptance.
            self.state = State.ISS_HANDBACK
            self.repeats = repeats
            if repeats >= 3:
                self._handback_exit(self.next_raster(now))
            else:
                self._next = replace(offer, stream_sample=self.next_raster(now), repeat=True)
            if reg.outcome == Registered.EXPIRED:
                return
        if resolution and reg.replaced and reg.replaced.stream_sample == self._waiting_ack:
            if self._deferred_ack == self._waiting_ack:
                now = max(now, self._deferred_slot - self.lead + 1)
            self._clear_ack_wait()
        if (
            resolution
            and self.state == State.ISS_DATA_ACK
            and reg.answered is not None
            and self._data_ack(obs)
            and qualifying
            and not obs.weak
            and reg.outcome != Registered.EXPIRED
            and not obs.provisional
            and reg.replaced.stream_sample not in self._speculative
        ):
            self._after_data_ack(obs, reg.answered + round(self.timing.cycle_s * self.fs))
            return
        if (resolution and self.state == State.ISS_DATA and reg.answered is not None
                and self._armed_repeat_of_data(reg.answered)
                and self._data_ack(obs) and qualifying and not obs.weak
                and reg.outcome != Registered.EXPIRED and not obs.provisional
                and reg.replaced.stream_sample not in self._speculative):
            # VE3KPG 11-25 14:00Z: the ack confirmed after the armed repeat
            # keyed, and the same first body went out 8 times. The next packet
            # keys one cycle of the class we last keyed after it (turn table
            # rule 1): 3.750 s behind a chirp or long (WS8EOC-40 12-12 21:31Z
            # proposed 96.294 behind the chirp of 95.044 and keyed nothing).
            last = max(reg.answered, self.last.stream_sample)
            kind = self._emissions.get(last, self.last).kind
            self._after_data_ack(obs, last + round(self.timing.period(kind) * self.fs))
            return
        if (resolution and self.state == State.ISS_HOLD and reg.answered is not None
                and obs.kind == Kind.WORD and not obs.provisional and not obs.weak
                and reg.outcome != Registered.EXPIRED and not self._handed_back()
                and self._idle_ack(reg)):
            # WS8EOC-80 12-10 22:22Z 51.612, 71.612: X27 behind a run of V27
            # confirmed after the slot keyed the idle packet again.
            self._idle_taken(reg, self.next_raster(now))
            return
        if (resolution and reg.replaced
                and self._speculative.get(reg.replaced.stream_sample, (None,))[0]
                in (State.IRS_BREAKIN, State.ISS_GRANT)):
            prior = self._speculative.pop(reg.replaced.stream_sample)[0]
            request = self._emissions.get(reg.responds_to)
            # Row 26, WS8EOC-80 12-17 05:26Z: the whole placed V27
            # confirms the same low-match grant; it takes no source bytes.
            if (obs.word == 'V27' and reg.outcome == Registered.CONFIRMED
                    and (not obs.weak or prior == State.IRS_BREAKIN
                         and self.breakin == 'stock' and obs.placed
                         and request is not None and request.kind == Kind.WORD
                         and request.word == 'Y27'
                         and obs.symbols_read == 27 and not obs.unexpected
                         and self._bare_word(obs) and self._on_peer_carrier(obs))):
                return
            self.link_events.append(dict(event='turn-withdrawn', at=obs.stream_sample, word=obs.word,
                                         keyed=reg.answered is not None))
            if reg.answered is not None:
                # The short is on the air and owns the turn: a sender whose
                # v13 draws no X27 keys it again on header B until one comes
                # (k0003 1526.161-1528.338).
                return
            # Not the grant: the request stands as if the read never came.
            self._turn_body = None
            self._requeue()
            self.state = prior
            self._next = None
        if (
            resolution
            and reg.replaced
            and reg.replaced.stream_sample in self._speculative
        ):
            prior, index, prior_repeats = self._speculative.pop(
                reg.replaced.stream_sample
            )
            data = prior in (State.ISS_DATA, State.ISS_DATA_ACK)
            request = self._emissions.get(reg.responds_to)
            if (prior == State.ISS_DATA_ACK and reg.outcome == Registered.EXPIRED
                    and reg.answered is not None and self._turn_body is None
                    and request is not None and request.purpose == 'counter-body'):
                # v13 is on the air behind the grant and owns the turn, the
                # request's bytes still uncredited (k0003 1526.161-1528.338).
                self.link_events.append(dict(event='turn-withdrawn', at=obs.stream_sample,
                                             word=obs.word, keyed=True))
                self._resend_after_ladder('V27')
                return
            ack = self._data_ack(obs) if data else self._ack(obs)
            ack = ack and reg.outcome != Registered.EXPIRED and not obs.provisional
            if data:
                ack = ack and qualifying and not obs.weak
            if ack:
                if data:
                    self._confirm_request_loan()
                if (data and reg.answered is not None
                        and self._armed_repeat_of_data(reg.answered)):
                    # Rows 13–14: a keyed body fallback did not key the
                    # speculative short; its whole ACK still retires the body.
                    self.state = prior
                    self._after_data_ack(obs, self.next_raster(now))
                    return
                if prior == State.ISS_DATA and self._data_packet is not None:
                    if self._shorts_follow(obs.word, prior):
                        self._resend_after_ladder(obs.word)
                    else:
                        self._commit_data(obs.word)
                    return
                if prior == State.ISS_DATA_ACK and reg.answered is not None:
                    if obs.word == 'W27':
                        self.state = prior
                        final = self._data_packet.final
                        self._commit_data(obs.word)
                        if final:
                            self._finish_data_turn(obs.stream_sample)
                        else:
                            self._advance(self.next_raster(now))
                        return
                    if self._shorts_follow(obs.word, prior):
                        self._resend_after_ladder(obs.word)
                    else:
                        body, shorts, kind = self._data_packet, self.ladder, self.data_kind
                        self._commit_data(obs.word)
                        if shorts:
                            # v13 is on the air behind the taken body: its
                            # ladder runs on and the next bytes follow it.
                            self._turn_body, self._turn_values = body, shorts
                            self.ladder, self.data_kind = shorts, kind
                if reg.answered is not None:
                    return
            elif reg.answered is not None:
                self.index = index
                self.repeats = prior_repeats
                # A Y27 head over a short speculated from data holds no ladder
                # state its body could resume: the data repeats on grid, after
                # the head's body.
                if (obs.word == "Y27" and reg.outcome != Registered.EXPIRED
                        and not data):
                    self._blocked_redue = True
                    self._next = None
                    return
                at = max(reg.answered, self.last.stream_sample) + round(self.timing.cycle_s * self.fs)
                if data:
                    self._turn_body = None
                    self.state = prior
                    self._rollback_until = at
                    self._retry_data(at)
                else:
                    self._short(at, index, repeat=True)
                return
            elif obs.word != "Y27" or reg.outcome == Registered.EXPIRED:
                at = (
                    self._next.stream_sample
                    if self._next
                    else self.next_raster(now)
                )
                if prior == State.ISS_DATA:
                    self.state = prior
                if data:
                    self._turn_body = None
                    self._retry_data(at)
                else:
                    self._short(at, index, repeat=True)
                return
            elif data:
                # Back to the data as if never speculated: the head registers
                # below and owns its answer slot, as any Y27 to our data does.
                self._turn_body = None
                self.state = prior
                self._next = None
        # Rule 6: a checked continuing peer packet ends the bare-word run.
        if (self._peer_v27 is not None and obs.frame is not None
                and obs.stream_sample > self._peer_v27 and not obs.provisional
                and not obs.weak and not obs.unexpected):
            self._peer_v27 = None
        if self._standing_v27_turn(reg, now):
            return
        if self._held_word_v27_run(reg, now):
            return
        if (resolution and reg.answered is not None and obs.kind != Kind.NORMAL
                and not (self.state == State.ISS_LADDER and self._walk_undo is not None
                         and reg.responds_to == self._walk_undo[0] and obs.kind == Kind.WORD)
                and not (obs.kind == Kind.LONG and obs.late_decode and obs.frame is not None)):
            return
        if resolution and reg.replaced and reg.replaced.kind != Kind.WORD:
            self._next = None
            if reg.replaced.kind == Kind.NORMAL and obs.kind in (Kind.LONG, Kind.CHIRP):
                self.pending.pop(obs.stream_sample, None)
                self._decided.discard(obs.stream_sample)
        if reg.outcome == Registered.EXPIRED:
            if self.state == State.ISS_DATA_ACK and self._data_packet:
                at = self.next_raster(now)
                self._retry_data(at)
            self.pending.pop(obs.stream_sample, None)
            if reg.replaced and reg.replaced.word == "Y27":
                self._blocked_redue = False
            return
        if self._v27_run_turn(reg, now):
            return
        if obs.unexpected and reg.outcome != Registered.EXPIRED:
            self.weak_ack = None
            return
        if (self.state == State.ISS_GRANT and obs.kind == Kind.NORMAL
                and obs.frame is None and obs.peer_raster_tail and not obs.provisional
                and not obs.weak and not self._bytes_waiting()):
            self.state = State.IRS_YIELD
            self._next = None
            return
        if (self.state == State.IRS_YIELD and obs.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                and obs.frame is None):
            return
        if self._handback_seed(reg, now):
            return
        if (obs.kind == Kind.NORMAL and obs.stream_sample not in self._decided
                and not (obs.frame is None and self.owns_data_slot())):
            self._next = None
        if obs.kind == Kind.NORMAL and obs.frame is None:
            self.pending.setdefault(obs.stream_sample,
                                    {"word": None, "accepted": False, "text": False})['body'] = obs
        if obs.kind in (Kind.LONG, Kind.CHIRP) and obs.frame is None:
            if self.chirp_follows(obs):
                return
            self.pending.setdefault(obs.stream_sample,
                {'word': None, 'accepted': False, 'text': False})['body'] = obs
            if not obs.provisional:
                self.link_events.append(dict(event=f'{obs.kind}-data-unread', at=obs.stream_sample))
            return
        if obs.kind in (Kind.BODY, Kind.CHIRP) or obs.kind in (Kind.NORMAL, Kind.LONG) and obs.frame is not None:
            if obs.frame is None:
                return
            if obs.kind == Kind.BODY and not obs.provisional and not obs.weak:
                self._opening_unread_head = self._opening_breakin_head = None
                self._opening_answer_head = None
            if (obs.kind == Kind.LONG and not obs.late_decode
                    and self.sf8_eligible is not None and not self.sf8_eligible(obs)):
                return
            if (self.close_context is not None and self.state in (State.ISS_CLOSE, State.IRS_ANSWER)
                    and source_payload(obs.frame.status, obs.frame.data)):
                self.close_context.progress_at = obs.stream_sample
            data_reply = False
            # Rows 22/28: retain an offered long's empty counter response
            # and an outstanding request's second counter; neither starts new data.
            # Rows 25/44: the confirmed head already established this
            # request, including a later BODY read without its old ISS association.
            # Row 48, k0003 1539.212: a decoded close supersedes
            # the Y27 head's request classification and keeps its X27.
            peer_request = (obs.frame.status.protocol in (0, 2) and (
                            self.pending.get(obs.stream_sample, {}).get('turn_request', False)
                            or self._peer_request(obs.stream_sample, None, obs)
                            and reg.responds_to == self.last.stream_sample
                            and not self._offers_turn(self.last)
                            and not (self._gateway_raster is not None and self._counter_reply(reg))))
            offer_request = (obs.kind == Kind.BODY and not obs.provisional
                             and not obs.weak and not obs.unexpected
                             and reg.outcome != Registered.DUPLICATE
                             and self.last is not None and self._offers_turn(self.last)
                             and reg.responds_to == self.last.stream_sample
                             and obs.frame.status.protocol in (0, 2)
                             and readable_source(obs.frame.status, obs.frame.data))
            idle_reply = (self.state == State.ISS_HOLD and self.last is not None
                          and self.last.kind == Kind.NORMAL
                          and reg.responds_to == self.last.stream_sample
                          and reg.responds_to != self._acked_idle)
            if (idle_reply and not obs.provisional and reg.outcome != Registered.DUPLICATE
                    and readable_source(obs.frame.status, obs.frame.data)
                    and obs.frame.status.protocol in (0, 2)):
                self._acked_idle = reg.responds_to
                self.counter = (self.counter + 1) % 4
                self._first_data = self._word_yield = False
                data_reply = True
                self._clear_ack_wait()
                self._next = None
            if (obs.kind in (Kind.BODY, Kind.NORMAL) and not obs.provisional
                    and reg.outcome != Registered.DUPLICATE
                    and obs.frame.status.protocol in (0, 2)
                    and readable_source(obs.frame.status, obs.frame.data)
                    # Rows 22/43: WS8EOC-80 12-16 14:56Z's empty 0x00
                    # request takes the offered FQ long before its V27 grant.
                    and (peer_request or offer_request or source_payload(obs.frame.status, obs.frame.data)
                         or obs.kind == Kind.BODY and obs.frame.status.protocol == 2)
                    and qualifying
                    # Row 28: a counter to our data body takes nothing; that
                    # body is still a request (k0003 1535.188 drew a second).
                    and not self._counter_reply(reg)
                    and (self._data_packet.kind in (Kind.BODY, Kind.NORMAL)
                         or self._data_packet.kind in (Kind.LONG, Kind.CHIRP)
                         and self._data_packet.final)):
                # The checked reply, including an empty turn request, accepts
                # our field before a synchronous client can queue more bytes
                # (rows 22 / 43, including a chirp whose Y27 is still provisional).
                data_reply = True
                final = self._data_packet.final
                self._commit_data()
                if final:
                    self._finish_data_turn(obs.stream_sample)
                self._clear_ack_wait()
                self._next = None
                self.link_events.append(dict(event='data-reply-ack', at=obs.stream_sample,
                                             responds_to=reg.responds_to))
            if self._closing_failure and self.state == State.IRS_CLOSE:
                due = self.answer_at(obs.stream_sample, obs.kind)
                if not self._decision_late(now, due):
                    self._break_in(due)
                return
            # Rows 22/25/44, k0003 1488.986: bytes the synchronous delivery
            # below queues do not turn the request's V27 into a counter.
            offer_counter = offer_request and self._bytes_waiting()
            try:
                identity = (obs.frame.status.byte, obs.frame.data)
                control_only = (
                    self._closing_failure
                    and obs.frame.status.protocol == 2
                    and readable_source(obs.frame.status, obs.frame.data)
                    or self._repeats_granted(obs.frame)
                )
                prefix = (self._opening_prefix if self._opening_negotiated
                          and obs.kind == Kind.LONG and self.state == State.IRS_ANSWER else None)
                if obs.frame.status.protocol == 1 and obs.kind not in (Kind.NORMAL, Kind.LONG):
                    self._cancel_credit('peer close')
                own_receipt = SourceReceipt(self._receive_epoch,
                    root if obs.kind in (Kind.BODY, Kind.CHIRP) else (obs.kind, obs.stream_sample),
                    identity)
                receipt = (own_receipt if obs.kind == Kind.BODY
                           else self._receipt)
                if self._peer_moved_on(obs) and self.adapter.settle():
                    self._receipt = self._body_long_receipt = None
                text = (None if control_only else self.adapter.accept(obs.frame, opening_prefix=prefix,
                    body_long=(receipt is not None and receipt.epoch == self._receive_epoch
                               and receipt == self._body_long_receipt),
                    changeover=obs.kind == Kind.BODY and obs.frame.status.protocol == 2,
                    counted=obs.kind in (Kind.NORMAL, Kind.LONG),
                    receipt_context=ReceiptContext(receipt, obs.kind),
                    admit=(lambda: self.sf8_eligible(obs)) if obs.kind == Kind.LONG
                    and not obs.late_decode and self.sf8_eligible else None))
            except P4LateFrame:
                raise
            except P4StreamFailure as exc:
                self._cancel_credit('unsupported source')
                self._clear_opening_credit()
                # Standing rule: a CRC-valid packet is peer activity;
                # an unsupported source stream cannot initiate row 47 close.
                self.application_failure = self.reason = str(exc)
                # Row 34: every peer packet draws an answer. One whose source
                # we cannot take is answered as an unread one, taking nothing.
                self.pending.setdefault(obs.stream_sample,
                    {'word': None, 'accepted': False, 'text': False})['body'] = obs
                # Rule 1: that answer is on this packet's raster.
                self._record_peer_phase(reg, now)
                return
            if not control_only and source_payload(obs.frame.status, obs.frame.data):
                # New source has moved past the packet the grant answered.
                self._granted = None
                self._yielded = False
                self._interrupted_peer = False
            self._watch_admitted = True
            self._record_peer_phase(reg, now)
            # Only a word clears the peer's next onset at request + 1.25 s.
            if (self.state == State.IRS_ANSWER and self._long_cycle_request()
                    and obs.kind == Kind.BODY and obs.stream_sample == self.peer_phase.onset):
                peer_request = True
            if (obs.kind in (Kind.BODY, Kind.NORMAL, Kind.LONG) and obs.frame.status.protocol in (0, 2)
                    and source_payload(obs.frame.status, obs.frame.data)):
                self._hold_until = None
            if self.managed_application:
                # This checked idle reply grants a turn that, without eligible
                # mail, returns to waiting. Keep the actual offer's timestamps,
                # but supersede any speculative control transaction.
                self._handback_pending = None
                if not (idle_reply and data_reply and self._handback_offer_open
                        and not self.app_done and not self._bytes_waiting()
                        and obs.kind == Kind.BODY and empty_turn(obs.frame.status, obs.frame.data)):
                    self._clear_offer()
            if obs.kind == Kind.LONG:
                self._sf8_acks[(obs.frame.status.byte, obs.frame.data)] = obs
            if not control_only and obs.kind in (Kind.NORMAL, Kind.LONG):
                result = self.adapter.result
                event = ('source-unclassified' if result.reason in (
                    'unclassified same-counter source', 'unclassified counter gap') else
                    'source-replay' if result.duplicate or result.replayed_source_bytes
                    or result.resegmented else 'source-accept')
                self.link_events.append(dict(event=event, at=obs.stream_sample,
                    kind=obs.kind, counter=obs.frame.status.counter, duplicate=result.duplicate,
                    replayed_source_bytes=result.replayed_source_bytes,
                    new_source_bytes=result.new_source_bytes, resegmented=result.resegmented,
                    reason=result.reason))
            if obs.kind == Kind.BODY and source_payload(obs.frame.status, obs.frame.data):
                self._body_read_at = obs.stream_sample
                self._read_after_body = None
                self._body_in_ladder = False
            elif self._read_after_body is None:
                self._read_after_body = obs.stream_sample
            if text is not None:
                if obs.kind == Kind.BODY and self.adapter.result.duplicate:
                    self._receipt = self.adapter.result.receipt
                    self._negotiation = 0
                    self._v49_root = None
                if self.adapter.last_credit:
                    self.link_events.append(dict(
                        event='opening-prefix-credit' if prefix else 'changeover-prefix-credit',
                        at=obs.stream_sample,
                        reason='opening negotiated long' if prefix else 'changeover body in counted packet',
                        prefix=(prefix or source_payload(obs.frame.status, obs.frame.data)[:self.adapter.last_credit]).hex(),
                        credited_source_bytes=self.adapter.last_credit,
                        remaining_source_bytes=len(source_payload(obs.frame.status, obs.frame.data))-self.adapter.last_credit,
                        delivered_bytes=len(text)))
                if (self._opening_source and obs.kind == Kind.BODY
                        and obs.frame.status.byte == 0 and len(obs.frame.data) == 31
                        and len(source_payload(obs.frame.status, obs.frame.data)) == 31):
                    self._opening_source = False
                    self._opening_prefix = obs.frame.data
                    self._receipt = own_receipt
                    self.adapter.candidate(own_receipt, obs.frame.data, 'opening')
                    self._negotiation = 0
                    self._v49_root = None
                elif (obs.kind == Kind.BODY and obs.frame.status.protocol == 2
                      and source_payload(obs.frame.status, obs.frame.data)):
                    self._receipt = own_receipt
                    self._negotiation = 0 if root == self._handoff_root else -1
                    self._v49_root = None
                    self._clear_opening_credit()
                # Row 14 / rule 7: shorts after a BODY re-send its bytes from
                # byte zero, whichever of our packets it answered: an offer
                # (WS8EOC/K4MSU 12-15), a V27 grant (VE3KPG-80 12-18 07:12Z)
                # or our own empty request (VE3KPG-80 12-20 04:23Z 1028.916).
                # An opening BODY owns one only at c0.
                elif (obs.kind == Kind.BODY and obs.frame.status.protocol == 0
                      and (obs.frame.status.counter == 0 or not self._opening_source)
                      and len(obs.frame.data) <= 31 and source_payload(obs.frame.status, obs.frame.data)):
                    self._receipt = own_receipt
                    # Rows 13/14: an offer reply credits the announced long;
                    # a c1 normal instead carries the next source bytes.
                    provenance = 'changeover' if root == self._handoff_root else 'body'
                    self.adapter.candidate(own_receipt,
                        source_payload(obs.frame.status, obs.frame.data), provenance)
                    self._negotiation = 0
                    self._v49_root = None
                    self._clear_opening_credit()
                else:
                    self._clear_opening_credit()
                if (self._receipt is not None and self.adapter.result.receipt == self._receipt
                        and self.adapter.result.state in ('spent', 'committed', 'cancelled')):
                    self._receipt = None
                    self._body_long_receipt = None
            if text is not None and obs.frame.status.extended:
                self.link_events.append(dict(event='source-extension', at=obs.stream_sample,
                    status=obs.frame.status.byte, prefix=obs.frame.data[:3].hex()))
            if obs.frame.status.protocol == 1:
                self.revoke_peer_watch()
                self._peer_cycle = self.timing.period(obs.kind)
                self._close_receive_epoch('peer close', terminal=True)
            due = self.answer_at(obs.stream_sample, obs.kind)
            if (obs.stream_sample in self._decided
                    and obs.stream_sample not in self._dropped):
                return
            if self._held_answer is not None and obs.stream_sample < self._held_answer.onset:
                return
            pending = dict(self.pending.get(obs.stream_sample,
                           dict(word=None, accepted=False, text=False)))
            if obs.stream_sample in self._dropped:
                pending.update(current_slot=obs.stream_sample, current_slot_accepted=True)
            pending.update(accepted=True, text=bool(text), body=obs,
                           responds_to=reg.responds_to, data_reply=data_reply,
                           counter_reply=self._counter_reply(reg),
                           peer_request=peer_request,
                           offer_request=offer_request,
                           offer_counter=offer_counter,
                           receive_epoch=self._receive_epoch,
                           source_root=root if obs.kind in (Kind.BODY, Kind.CHIRP) else None,
                           watch_recovery=self._watch_recovery,
                           peer_handover=self._awaiting_peer_turn)
            if self._awaiting_peer_turn and source_payload(obs.frame.status, obs.frame.data):
                self._awaiting_peer_turn = False
            checked = reg.outcome in (Registered.NEW, Registered.CONFIRMED,
                                      Registered.ENRICHED, Registered.EXTENDED)
            if (checked and self.breakin == 'stock' and (obs.late_decode or self._past(now, due))
                    and not (obs.provisional or obs.weak or obs.unexpected)
                    and not (peer_request or offer_request or data_reply or pending['counter_reply'])
                    and self.state in (State.IRS_ANSWER, State.IRS_BREAKIN)):
                # A late copy of the request we granted still draws V27.
                granted = (obs.kind == Kind.BODY and self._last_ack is not None
                           and self._last_ack[1].purpose == 'peer-grant'
                           and self._last_ack[0] == (obs.frame.status.byte, obs.frame.data))
                self._offer_unanswered = (
                    obs.stream_sample if obs.frame.status.protocol == 2 and not granted else None)
            answer = self._accepted_answer(obs, pending, checked=checked)
            if answer is not None and not obs.provisional and not obs.weak:
                pending['answer'] = self._hold_answer(obs, answer, pending)
            self._decided.discard(obs.stream_sample)
            self._dropped.discard(obs.stream_sample)
            if self._next is not None and not self._next.current_slot_accepted:
                self._next = None
            if obs.late_decode or self._past(now, due):
                if obs.late_decode:
                    # Rows 7/35, WS8EOC 18:21Z 49.760: history may
                    # arrive after several slots; answer in the next keyable one.
                    cycle = self._answer_cycle(obs)
                    due += max(0, (now + self.lead - due - 1) // cycle) * cycle
                self._defer(obs.stream_sample, pending, due)
            else:
                self.pending[obs.stream_sample] = pending
            return
        if obs.word == "Y27":
            if self.state == State.ISS_CLOSE and not close_request:
                return
            # As IRS a weak head cannot hold its slot for a body (K4MSU 1116 41.006
            # keyed nothing); the slot's silence answer repeats the held one.
            self._blocked_redue = not (obs.weak and self.state == State.IRS_ANSWER)
            if obs.stream_sample not in self._decided:
                pending = self.pending.setdefault(
                    obs.stream_sample, {"accepted": False, "text": False}
                )
                pending["word"] = obs
                pending["counter_head"] = reg.responds_to if self._counter_head(reg) else None
                if self._opening_wait and self._opening_repeat and self._next is not None:
                    self._withdrawn = self._next
                self._next = None
            return
        if reg.replaced and reg.replaced.word == "Y27":
            self.pending.pop(obs.stream_sample, None)
            self._blocked_redue = False
        if self._rollback_until is not None:
            return
        if (self._unread_opening_body() and obs.kind == Kind.SHORT and obs.value is not None
                and not obs.provisional and not obs.weak and not obs.unexpected):
            # K4MSU 12-07 04:33Z: its opening body unread, it stepped down v8,
            # v59, v58, v57 and each drew the V27 we held for the body. Its
            # shorts say it is sending; we answer them as the receiving station.
            self._opening = self._opening_wait = False
            self._opening_unread_head = self._opening_breakin_head = None
            self._opening_answer_head = self._opening_hold = None
            self.ladder = self._payload_ladder
            self.index = 0
            self.state = State.IRS_ANSWER
        if (self.state == State.IRS_YIELD or
                self.state == State.IRS_BREAKIN and obs.frame is not None) and obs.kind in (
            Kind.SHORT,
            Kind.LONG,
            Kind.NORMAL,
        ):
            self.state = State.IRS_ANSWER
        if (self.state == State.ISS_GRANT and self.offers_turn() and obs.kind == Kind.SHORT
                and obs.stream_sample - self.last.stream_sample < round(self.timing.period(Kind.BODY)*self.fs)
                and obs.value is not None and not obs.provisional and not obs.weak
                and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED)):
            # Its request answered by our 0x40 body, the other station keys
            # the shorts of its turn in the cycle behind that body (S2 113.060
            # v13, 114.310 v60): it is sending, and they draw the words any
            # short does.
            self._next = None
            self._clear_ack_wait()
            self._hold_until = None
            self.state = State.IRS_ANSWER
            self._open_receive_epoch(obs.stream_sample)
        if (self.state == State.IRS_BREAKIN and self.breakin == 'stock'
                and self.peer_watch is not None and obs.kind == Kind.SHORT
                and obs.value is not None and not obs.provisional and not obs.weak
                and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED)):
            # WS8EOC 12-09 49.75-62.25 s: behind our 0x40 body it keyed v10
            # eleven times. A station keying shorts is sending; they draw the
            # words any short does, and the request waits out its cooldown.
            self._recover_peer_turn()
        if self.state in (State.IRS_ANSWER, State.IRS_CLOSE):
            if (self.state == State.IRS_ANSWER and self._bare_word(obs)
                    and obs.word == 'V27' and not obs.provisional and not obs.weak
                    and not obs.unexpected
                    and self.close_context is None
                    and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)
                    and self.last is not None and self.last.kind == Kind.WORD
                    and obs.stream_sample > self.last.stream_sample
                    and reg.responds_to in (None, self.last.stream_sample)):
                on_raster = self._in_answer_slot(obs.stream_sample, self.last, repeated=True)
                if (self.breakin == 'stock' and on_raster and self._turn_data_ready()
                        and not self._decision_late(now, self._own_slot())
                        and self.last.state == State.IRS_ANSWER
                        and self.last.ack_identity is not None
                        and self.last.peer_control is None):
                    # Trimode goes IRS after its last normal packet without a 0x40 offer,
                    # answering our word on our raster: we key at its turnaround
                    # (K4MSU 17:11Z V27 24.107, our slot 24.434).
                    # The request is always empty: its waveform is prepared before
                    # the V27, and a request body's data is not counted delivered
                    # (paper 1.4 step 5); the data follows the grant.
                    self._gateway_irs_request(obs, now)
                elif self.breakin != 'stock' and on_raster and self._turn_data_ready():
                    # Legacy entries request after a control answer too;
                    # stock requires the confirmed run above.
                    self._break_in(self.next_raster(now))
                return
            if obs.kind not in (Kind.SHORT, Kind.LONG, Kind.NORMAL):
                return
            if obs.kind == Kind.SHORT and obs.value is None and self._announced_phase is not None:
                # Rows 4/34, rule 1: an unread field cannot replace the
                # announced raster (12-12 VE3KPG/K4MSU/WS8EOC repeats).
                return
            due = self.answer_at(obs.stream_sample, obs.kind)
            read_short = (obs.kind == Kind.SHORT and obs.value is not None
                          and not obs.provisional and not obs.weak and not obs.unexpected
                          and reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED))
            if self._announcing_repeat(obs) and self._announced_phase is not None:
                phase = self._announced_phase
                first = self.answer_at(phase.onset, phase.kind) + self._repeat_shift
                owned = first + round((due-first)/phase.cycle)*phase.cycle
                # Rows 4/35b/36, rule 1: VE3KPG-40 12-12 19:39Z,
                # K4MSU-80 12:52Z and WS8EOC-40 14:23Z keep U27 on
                # the announced raster, with no intervening short answers.
                gap, slack = abs(due-owned), round(.035*self.fs)
                if gap > slack:
                    # On a long path the called station's long answer falls
                    # inside the third short. Hold U27 for its answer slot.
                    if (self._repeat_shift and read_short
                            and abs(gap-round(self.timing.cycle_s*self.fs)) <= slack
                            and (self._next is None or self._next.word == 'U27')):
                        self._next = self._held_proposal(self._slot_from(first, phase.cycle, due))
                    return
                due = owned
            if (self._callee_opening is not None and obs.kind == Kind.SHORT
                    and obs.value is not None and not obs.provisional and not obs.weak
                    and not obs.unexpected and self._callee_answer(reg, due, now) is not None):
                return
            # Let the interrupted sender announce its outstanding packet before close.
            resuming = (read_short and self._interrupted_peer and self._awaiting_peer_turn
                        and (obs.value == 13 or obs.value >= 48))
            if (read_short and obs.value != 37 and not resuming
                    and self.managed_application and self.app_done and self._awaiting_peer_turn
                    and not self._closing_failure and not self.outbox.inflight
                    and not self._bytes_waiting()):
                # Rows 47–49 / rule 8: drained outbound mail closes in the
                # peer's answer slot. WS8EOC-80 14:56Z's v45 is an idle rung,
                # not a close; physical admission still owns a late key.
                # No stock tape covers this terminal-mail/v45 suffix.
                self._body(due, 0x20, State.ISS_CLOSE)
                return
            if self._decision_late(now, due):
                if (self.state == State.IRS_ANSWER and obs.kind == Kind.SHORT
                        and not obs.provisional and not obs.weak and not obs.unexpected
                        and reg.outcome in (Registered.NEW, Registered.ENRICHED,
                                            Registered.CONFIRMED)):
                    word = (self._answer_53(obs, due) if obs.value == 53
                            else self._short_word(obs))
                    if word is not None:
                        self._hold_control(reg, Proposal(Kind.WORD, due, word=word, state=self.state,
                            peer_control=obs.value, responds_to=obs.stream_sample))
                return
            if (self.state == State.IRS_ANSWER and obs.kind == Kind.SHORT
                  and obs.value == 53):
                if obs.provisional:
                    return
                word = self._answer_53(obs, due)
                if word is not None:
                    self._next = Proposal(Kind.WORD, due, word=word, state=self.state,
                                          peer_control=53, responds_to=obs.stream_sample)
            elif ((self.app_done or self.state == State.IRS_CLOSE) and self._wants_turn()
                  and (self.breakin != 'stock' or read_short and not resuming)
                  and not (obs.kind == Kind.SHORT and obs.value is not None and obs.value >= 48)
                  and not self._request_cooling(obs, due)):
                # The observed onset can differ by a few samples from the
                # accepted peer clock. Snap from readiness, not that onset's
                # slightly later answer timestamp, to keep a feasible slot.
                # An incomplete long packet still owns its full receive span.
                phase_ready = (self.peer_phase is not None and
                               (obs.kind != Kind.LONG or
                                obs.frame is not None and not obs.provisional))
                self._break_in(self.breakin_due(now) if phase_ready else due)
            elif obs.kind == Kind.SHORT and not obs.provisional:
                self._next = Proposal(Kind.WORD, due, word=self._short_word(obs), state=self.state,
                                      peer_control=obs.value, responds_to=obs.stream_sample)
            return
        if obs.kind != Kind.WORD:
            return
        if self._handed_back():
            return
        if self.state == State.ISS_HOLD and self._idle_ack(reg):
            if obs.provisional:
                self._wait_for_ack(obs)
            elif not obs.weak:
                self._idle_taken(reg, self.next_raster(now))
            return
        if (self.state == State.IRS_BREAKIN and self.peer_watch is not None
                and self.last is not None and self.last.purpose == 'counter-body'
                and obs.word in p4words.STEPS and self._bare_word(obs)
                and not obs.weak and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.CONFIRMED,
                                    Registered.ENRICHED, Registered.EXTENDED)
                and self._in_answer_slot(obs.stream_sample, self.last, repeated=True)
                and self._on_peer_carrier(obs)):
            # Row 46: a word in our counter body's answer slot is the peer
            # answering on our raster, attributed or not. Held, the unread
            # counter's raster refused every body behind a V27 run.
            self._release_counter_guard()
        if (self.state == State.IRS_BREAKIN and self._data_packet is not None
                and self._data_packet.purpose == 'counter-body' and self._data_ack(obs)
                and self._body_ack(reg) and self._bare_word(obs)
                and not obs.weak and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.CONFIRMED,
                                    Registered.ENRICHED, Registered.EXTENDED)
                and self._in_answer_slot(obs.stream_sample, self._emissions[reg.responds_to])
                and self._on_peer_carrier(obs)
                and (obs.word_span_supported or obs.symbols_read == 27
                     or obs.provisional and obs.symbols_read == 20
                     or obs.provisional and obs.word == 'V27'
                     or obs.extent_s is not None and obs.extent_s >= .240)):
            # Rows 13–15/28: k0003 1461.861 V27 grants the body sender,
            # replaying its prefix through the ladder (row 14).
            # VE3KPG-40 12-17 48.468 W27 / 75.317 T27 and WS8EOC-40
            # 34.711 W27 also take it and grant the next sender packet.
            # K4MSU-40 12-12 42.813 answers its body even behind the
            # 43.140 copy: the taking word belongs to the body it answered.
            self.link_events.append(dict(event='turn', at=obs.stream_sample,
                                         word=obs.word, responds_to=reg.responds_to))
            self.state = State.ISS_DATA_ACK
            self._counter_raster = None
            self._grant_word = obs.word
            if obs.provisional:
                if self._shorts_follow(obs.word):
                    # Row 14's provisional V27 owes v13 on this raster,
                    # with no source credit until the whole read resolves.
                    self._speculative[obs.stream_sample] = (self.state, self.index, self.repeats)
                    self._short(self._turn_raster(now), 0)
                else:
                    self._key_ahead(obs, self._turn_raster(now), reg.responds_to)
                    self._wait_for_ack(obs)
            else:
                self._after_data_ack(obs, self._turn_raster(now))
            return
        if (obs.word == "V27" and self._grant_ack(reg)
                and self.breakin != 'stock'):
            if (self._long_peer_open() and (obs.weak or obs.unexpected
                    or reg.outcome not in (Registered.NEW, Registered.CONFIRMED, Registered.ENRICHED)
                    or not (obs.extent_s is not None and obs.extent_s >= .240
                            or obs.extent_s is None and obs.word_span_supported))):
                return
            if obs.provisional:
                self._wait_for_ack(obs)
                return
            self.link_events.append(dict(event='turn', at=obs.stream_sample,
                                         word=obs.word, responds_to=reg.responds_to))
            due = self._turn_raster(now)
            if self.sends_data:
                self._begin_data_turn(due, word_yield=True, grant_word=obs.word)
            else:
                self._advance(due)
            return
        if (self.state == State.IRS_BREAKIN and self._offered_turn_answer(reg, now)
                or self.state == State.ISS_GRANT and obs.word == 'V27' and self.ladder
                and self._offered_turn_answer(reg, now)):
            if obs.provisional:
                # The grant's last symbol lands about 60 ms before our slot
                # (S2 112.733, v13 at 113.060; k0003 1482.737, 1483.060):
                # the short keys on the provisional read.
                self._speculative[obs.stream_sample] = (self.state, self.index, self.repeats)
            self.link_events.append(dict(event='turn', at=obs.stream_sample,
                                         word=obs.word, responds_to=reg.responds_to))
            self._begin_data_turn(self._turn_raster(now), grant_word=obs.word,
                                  offered_body=self.last)
            return
        if self.state == State.IRS_BREAKIN:
            if self._breakin_granted(reg):
                # Row 26 / WS8EOC-80 12-17 05:26Z: taking the head's
                # slot must remain reversible until its whole word agrees.
                if obs.provisional:
                    self._speculative[obs.stream_sample] = (self.state, self.index, self.repeats)
                self._take_breakin_turn(reg, now)
            elif (not obs.provisional and obs.word != "V27"
                  and not self.reply_pending_before(self._own_slot(), now,
                                                    exclude_reply=self.last)):
                self.state = State.IRS_ANSWER
            return
        if self.state == State.ISS_CLOSE:
            return
        if self.state == State.ISS_GRANT:
            if obs.provisional or not self.ladder:
                return
            self._requeue()
            self._short(self.next_raster(now), 0)
            return
        if self.state == State.ISS_LADDER:
            target = self._emissions.get(reg.responds_to)
            if target is None or target.kind != Kind.SHORT or self.index >= len(self.ladder):
                return
            if not self._opening and (obs.weak or reg.outcome == Registered.DUPLICATE
                                      or not self._in_answer_slot(obs.stream_sample, target)):
                return
            stale = self._walk_stale
            if stale is not None and stale[0] < reg.responds_to < stale[1]:
                return
            late = self._late_rung_take(reg, obs, now)
            if target is not self.last and not late and not (
                    # Read behind the key of the rung's next copy, the word
                    # answers the rung all the same. Not an announcing rung:
                    # its receiver keeps the long phase of the copy it
                    # answered (rows 35b/37), and a stock sender repeats the
                    # rung until an answer to its latest copy lands on that
                    # phase (K4MSU-40 12-18 16:00Z v49/B to 91.609, long at
                    # 92.859; K4MSU-80 06:05Z keyed it 1.25 s off at 60.034).
                    not obs.provisional and self.last.repeat
                    and announced(target.value) is None
                    and (target.kind, target.value) == (self.last.kind, self.last.value)
                    and target.stream_sample < obs.stream_sample < self.last.stream_sample):
                return
            if (self._opening and target.value == 38
                    and (obs.weak or obs.unexpected
                         or reg.outcome not in (Registered.NEW, Registered.CONFIRMED,
                                                Registered.ENRICHED, Registered.EXTENDED))):
                return
            if self._opening_wait:
                if not obs.provisional and not obs.weak:
                    # K4MSU-80 12-11 06:37Z: a callee answering every v38 is
                    # there; the wait runs out only on slots with nothing read.
                    end = target.stream_sample + round(11*self.timing.cycle_s*self.fs)
                    end = min(end, self.session_end or end)
                    self._opening_end = max(self._opening_end or end, end)
                    self._opening_wall_end = max(self._opening_wall_end or 0.,
                                                 self._wall_clock() + 10*self.timing.cycle_s)
                    if self._ack(obs):
                        self._opening_repeat = True
                return
            if self._ack(obs):
                if target.value != self.ladder[self.index]:
                    return
                if self.idling():
                    if self._idle_over() and not obs.provisional:
                        self._body(self.next_raster(now), 0x20, State.ISS_CLOSE)
                        return
                    self._idle_step(obs.word)
                if not obs.provisional:
                    if self._rung_word != 'U27':
                        self._rung_word = obs.word
                    self._train_active = False
                    self._hear(obs.word)
                next_index = self.index + 1
                if next_index < len(self.ladder):
                    if obs.provisional:
                        self._speculative[obs.stream_sample] = (
                            self.state,
                            self.index,
                            self.repeats,
                        )
                    self._short(self.next_raster(now), next_index)
                elif self._opening and target.value == 38:
                    self._opening_wait = True
                    self._opening_repeat = True
                    # The wait for the callee's first body is ten slots behind
                    # the v38 it took: copies it answered with the word it
                    # keyed to v7 were not read and spend none of it.
                    end = target.stream_sample + round(11*self.timing.cycle_s*self.fs)
                    self._opening_end = min(end, self.session_end or end)
                    self._opening_wall_end = self._wall_clock() + 10*self.timing.cycle_s
                    self._next = None
                    self._clear_ack_wait()
                elif obs.provisional:
                    at = self.next_raster(now)
                    if at > self._own_slot() or not self._leave_on_provisional(obs, at):
                        self._wait_for_ack(obs)
                else:
                    self._leave_rung(self.next_raster(now))
            elif not self._train_active and not (obs.provisional and obs.weak):
                if target is not self.last and obs.word == self._heard_before():
                    # No answer to the copy before; the copy on the air waits
                    # for its own.
                    return
                # The word ends too close to our slot for its whole read to
                # decide it (S2 10.282 X27, v60 again at 11.532).
                # A placed 20-symbol read can decide the slot before the
                # whole word arrives. An unnamed or older head cannot.
                heard = target is self.last and (not obs.provisional
                                                  or obs.placed and obs.symbols_read >= 20)
                self._repeat(now, heard=obs.word if heard else None)
        elif self.state in (State.ISS_DATA, State.ISS_DATA_ACK):
            if self._data_packet is None or obs.stream_sample <= self._data_packet.stream_sample:
                return
            if not qualifying:
                return
            if (obs.provisional and self._data_refused(obs.word, reg.responds_to)
                    and not obs.weak
                    and self._key_ahead(obs, self.next_raster(now), reg.responds_to)):
                return
            if self._data_ack(obs):
                if obs.provisional:
                    if obs.weak:
                        self._wait_for_ack(obs)
                    elif not (obs.word in ('X27', 'T27', 'W27') and self._first_data
                              and self._data_packet.kind == Kind.BODY) and (
                            obs.word != 'W27' and self.state == State.ISS_DATA_ACK and self.ladder
                            and self._data_packet.kind != Kind.LONG
                            or self.state == State.ISS_DATA and self._first_body_opens_ladder()):
                        # The first body's ack ends 62 ms before our next
                        # slot; the ladder short keys on its provisional read.
                        self._speculative[obs.stream_sample] = (
                            self.state,
                            self.index,
                            self.repeats,
                        )
                        self._short(self.next_raster(now), 0)
                    elif not self._key_ahead(obs, self.next_raster(now), reg.responds_to):
                        self._wait_for_ack(obs)
                    return
                self._after_data_ack(obs, self.next_raster(now))
            elif not self._train_active and (not obs.provisional or
                    obs.word == 'T27' and not obs.weak and not obs.unexpected
                    and self._data_packet.payload
                    and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)):
                # Row 7 / S2 67.460, K4MSU 15:49Z: held T27 keeps data
                # in its form while the whole read waits, without byte credit.
                # No stock tape covers provisional-read scheduling.
                self._repeat(now, heard=obs.word, answered=reg.responds_to)

    def _first_body_opens_ladder(self):
        """A first body whose ack opens the turn's robust-short ladder."""
        return (self._first_data and self.data_kind == Kind.LONG and bool(self.ladder)
                and self._data_packet.kind == Kind.BODY and not self._data_packet.final
                and not self._closing_failure and self.sends_data)

    def _armed_repeat_of_data(self, at):
        keyed = self._emissions.get(at)
        packet = self._data_packet
        return (keyed is not None and packet is not None
                and keyed.kind == packet.kind and keyed.payload == packet.payload
                and keyed.status == packet.status)

    def _after_data_ack(self, obs, at, *, advance_counter=True):
        # k0003 1474.634: V27 grants the turn even when the counter body repeats.
        self._confirm_request_loan()
        packet = self._data_packet
        final = packet.final
        offered = final and self.breakin == 'stock' and packet.status & 0x60 == 0x40
        first_body = self._data_packet.kind == Kind.BODY and self._first_data
        if self._shorts_follow(obs.word):
            self._resend_after_ladder(obs.word)
            self.index = 0
            self.state = State.ISS_LADDER
            self._short(at, 0)
            return
        self._commit_data(obs.word, advance_counter=advance_counter)
        if (obs.word == 'T27' and packet.kind == Kind.NORMAL
                and self.after_t27_normal_short == 'announce'):
            self._turn_body, self._turn_values = packet, (announcing(4, self.counter),)
            self.index = 0
            self.state = State.ISS_LADDER
            self._short(at, 0)
            return
        if obs.word == 'W27' and (shorts := self._w27_normal_ladder(packet)):
            self._enter_w27_ladder()
            self._turn_body, self._turn_values = packet, shorts
            self.index = 0
            self.state = State.ISS_LADDER
            self._short(at, 0)
            return
        if offered and packet.kind in (Kind.LONG, Kind.CHIRP):
            if self.outbox.queued or self.app_done:
                self._data(at)
            else:
                self._next = self._fill_long_class(at, self.data_kind, self.counter,
                    self.long_level if self.data_kind == Kind.LONG else None)
        elif offered:
            # A plain word to our offer leaves us the turn: the sender holding
            # nothing walks the idle rungs from the next slot, 13, 12, 11, 10,
            # then the 0x40 normal (k0003 1482.737 V27 -> 1483.060-1488.061).
            self._idle_turn(at, packet)
        elif final:
            self._finish_data_turn(obs.stream_sample)
        elif first_body and self.data_kind == Kind.LONG or self.state == State.ISS_DATA_ACK:
            self._advance(at)
        else:
            self._data(at)

    def _close_on_hold(self, due, reason):
        # Standing rule "never fix a stall by disconnecting"; rows 34/46
        # retain the answer while peer controls still decode.
        self._next = self._held_proposal(due)

    def _taken_short(self, value):
        held = self._held_answer
        return (held is not None and held.kind == Kind.SHORT
                and (held.acknowledged or held.copy)
                and held.answer.receive_epoch == self._receive_epoch
                and held.generation == self._peer_generation
                and value is not None and value == held.answer.peer_control
                # Opening v7/v38 have no stock repeat-answer tape.
                and not (value in (7, 38) and self._receive_epoch == 0
                         and not self._receive_active))

    def _short_word(self, obs):
        """The word for a peer's robust short: U27 to one that announces a
        long or chirp (k0003 1476.211 v60, 1490.237 v61; S1 94.600 v59), T27
        to the idle rungs that draw it on tape, and otherwise the word that
        takes a packet. A short whose value went unread is answered as one
        that announces nothing."""
        value = obs.value
        if self._taken_short(value):
            # Row 35b: taken shorts retain their word, including U27
            # (VE3KPG-40 12-12 19:39Z, K4MSU-80 12:52Z,
            # WS8EOC-40 14:23Z).
            return self._held_answer.answer.word
        position, previous = 0, None
        if value is not None and value < 48:
            for registered in reversed(self.events):
                rung = registered.observation
                if (rung.provisional or rung.weak or rung.unexpected
                        or registered.outcome not in (
                            Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED)
                        or rung.stream_sample > obs.stream_sample):
                    continue
                if (rung.kind != Kind.SHORT or rung.value is None or rung.value >= 48
                        or self._receive_boundary is not None
                        and rung.stream_sample < self._receive_boundary):
                    break
                if rung.value >> 2 != value >> 2:
                    continue
                if rung.value != previous:
                    position += 1
                    previous = rung.value
        # Row 38: T27 never to a group's first rung (0/7), then second 5/7,
        # third 1/2, fourth 1/1. The third-position choice and groups 0-3 and
        # 32-35 have no tape; plain words held VE3KPG in its groups (18:15Z).
        word = ack_word(self._register, 'announce' if value is not None and value >= 48
                        else 'up' if position >= 2 else 'taken')
        if value is None:
            self.link_events.append(dict(event='unmeasured-peer-ack', at=obs.stream_sample,
                                         value=None, header=obs.header, word=word))
        return word

    def _announcing_repeat(self, obs):
        phase = self._announced_phase
        return (obs.kind == Kind.SHORT and phase is not None
                and phase.generation == self._peer_generation
                and obs.value == phase.identity[2])

    def _request_cooling(self, obs, due):
        """A robust short under the request cooldown draws its word: admission
        would refuse the request and leave the slot empty (WS8EOC 12-09,
        v57 x17 from 63.50 s)."""
        return (self.breakin == 'stock' and self.state == State.IRS_ANSWER
                and obs.kind == Kind.SHORT and not self._invited()
                and self.next_offer_at is not None and due < self.next_offer_at)

    def _answer_53(self, obs, due):
        """The word for this v53 copy, or None once an unchanged hold reaches its bound."""
        copies = max(1, len(self._unsupported_copies))
        # Mail waits for peer completion or its application progress deadline;
        # a count of control copies establishes neither data nor a turn offer.
        if self.v53_hold and copies >= self.v53_hold and not self.managed_application:
            # WS8EOC 1107 held v53 41 times under U27 until the operator
            # interrupted, which cost the closing ID. Chirps have followed
            # 1, 3, 7 and 17 copies; holds ran 41 and 99.
            leave = self._wants_turn(due)
            self.link_events.append(dict(event='v53-hold-exit', at=obs.stream_sample, copies=copies,
                                         action='break-in' if leave else 'answer'))
            if leave:
                self._break_in(due)
            else:
                return ack_word(self._register, 'announce')
            return None
        return ack_word(self._register, 'announce')

    def _peer_request(self, sample, word, incoming):
        """A Y27 head answering our packet while we send is the peer asking
        for the turn, its body read or not: a body runs 0.47 s into our next
        slot, so nothing of ours keys there (K4MSU-80 12-12 04:44Z 150.357,
        a 0x40 request behind our v13/B)."""
        # Row 22 / rule 6: Y27 remains a request with either CRC outcome.
        if self.pending.get(sample, {}).get('turn_request'):
            return True
        if (self.pending.get(sample, {}).get('offered_head')
                and (incoming is None or incoming.frame is None)
                and word is not None and word.word == 'Y27'
                and not word.provisional and not word.weak and not word.unexpected):
            # Row 22: the unread head still draws a word grant (k0003
            # 1488.986 -> 1489.910). A decoded body keeps its counter option.
            return True
        return (self.breakin == 'stock' and not self._opening and self.close_context is None
                and (self.state in (State.ISS_LADDER, State.ISS_DATA, State.ISS_DATA_ACK)
                     # Rows 22/26: the confirmed Y27 already transferred IRS,
                     # but its unread BODY still needs the current peer grant.
                     # A checked BODY retains its offered-turn counter choice.
                     or self.state == State.IRS_ANSWER and incoming is None
                     and self.pending.get(sample, {}).get('opening_body') is False)
                and (incoming is not None and incoming.kind == Kind.BODY
                     and incoming.frame is not None and incoming.frame.status.protocol in (0, 2)
                     and not incoming.provisional and not incoming.weak and not incoming.unexpected
                     or incoming is None and word is not None and word.word == 'Y27'
                     and not word.provisional and not word.weak and not word.unexpected)
                and self.last is not None and self._in_answer_slot(sample, self.last))

    def _answer_peer_request(self, due, sample, *, received_data=False):
        self._ladder_head_onset = None
        # Rows 25/44, w0913 521.836, k0006 1622.386; K4MSU
        # 12-17 97.808: renewed Y27 behind our ladder earns V27.
        # Rows 22/26: taken bytes cannot counter again; V27 grants the peer.
        self._requeue()
        self._data_packet = self._turn_body = self._data_ahead = None
        self._speculative.clear()
        self._clear_ack_wait()
        self._gateway_raster = self._gateway_listen = None
        # Row 22: a data-bearing request has already begun the peer's turn.
        self._awaiting_peer_turn = not received_data
        self._peer_grant_request = sample
        self.state = State.IRS_ANSWER
        self._next = Proposal(Kind.WORD, due, word='V27', state=State.IRS_ANSWER,
                              purpose='peer-grant', current_slot=sample)

    def _lend_to_request(self, sample):
        """VE3KPG-80 12-24 01:08Z 325.318: the 0x60 long must not go
        again. Its Y27 alone cannot distinguish a request from a close."""
        packet, ahead = self._data_packet, self._data_ahead
        if packet.payload != self.outbox.inflight:
            return False
        successor = b''
        if ahead is not None and ahead.keyed is not None and not ahead.refused:
            packet = ahead.keyed
            successor = packet.payload
        if (packet.kind not in DATA_KINDS or self.last is None
                or (self.last.kind, self.last.payload) != (packet.kind, packet.payload)
                or successor and not self.outbox.arq._outbuf.startswith(successor)):
            return False
        if self.outbox.inflight or successor:
            self.outbox.hold(successor)
            self._request_loan = sample, self.last
        self._commit_data()
        return packet.final

    def _read_request_reply(self, reg):
        # 12-24 02:24Z: v53 at 213.41 is the first read behind Y27 at 204.66.
        obs = reg.observation
        if (obs.provisional or obs.weak or obs.unexpected
                or reg.outcome not in (Registered.NEW, Registered.CONFIRMED,
                                       Registered.ENRICHED, Registered.EXTENDED)):
            return
        at = self._request_loan[0]
        behind = obs.stream_sample - at
        slack = round(.035*self.fs)
        if (behind < -slack or behind <= 0 and obs.kind != Kind.BODY
                or reg.replaced is not None and reg.replaced.stream_sample < at - slack):
            return
        if obs.kind == Kind.SHORT:
            if obs.value in (None, 29, 37):
                return
        elif obs.kind not in DATA_KINDS or obs.frame is None:
            return
        elif obs.frame.status.protocol == 1:
            self.outbox.requeue_all()
            self._request_loan = None
            return
        elif obs.kind == Kind.BODY:
            cycle = round(self.timing.period(Kind.BODY) * self.fs)
            if abs(behind - round(behind/cycle)*cycle) > slack:
                return
        self._confirm_request_loan()

    def _confirm_request_loan(self):
        if self._request_loan is None:
            return
        (at, packet), self._request_loan = self._request_loan, None
        self.outbox.confirm_held()
        self._turn_moved, self._yielded = True, False
        event = dict(event='data-reply-ack', at=at, responds_to=packet.stream_sample)
        if packet.status & 0x60 == 0x40:
            event.update(event='IssAck', word='Y27', heard=self._heard, verdict='ack')
        self.link_events.append(event)

    def _wants_turn(self, candidate=None, *, offered=False, invited=False):
        if self.state == State.IRS_CLOSE and not self._closing_failure:
            return False
        # Recovery retires the crossing watch, but keeps its reoffer cooldown.
        # The cooldown spaces requests nobody asked for. An offer is answered in
        # its slot: WS8EOC 12-09 offered eleven times (0x42, 34.75-47.25 s) into
        # a cooldown that had 13 s left, and every slot under it went unkeyed.
        if self.peer_watch is not None or self.next_offer_at is not None:
            if self.next_offer_at is not None and not (invited or self._invited()):
                if not self.managed_application or self.app_done:
                    return self.app_done
                if candidate is not None and candidate < self.next_offer_at:
                    return False
            if self._deferred is not None or self._accepted_proposal is not None:
                return False
        if self.close_context is not None and self.state == State.IRS_ANSWER:
            return False
        if self.close_context is not None and self.close_context.grants:
            return self.state == State.IRS_CLOSE
        eligible = (self._turn_data_ready() if self.managed_application else
                    self.sends_data and self._bytes_waiting() if self._long_peer_open()
                    else self.outbox.queued and self.allow_breakin)
        return (eligible or offered or self.app_done
                or self.state == State.IRS_CLOSE)

    def _break_in(self, due, *, peer_raster=True):
        if self._counter_raster is not None and self.state == State.IRS_BREAKIN:
            # Rows 28/30: an unanswered counter body repeats the request;
            # its word answer and the peer's packet watch remain independent.
            due = self._counter_due(due-self.lead) if peer_raster else due
            if (self.data_kind == Kind.BODY and self._data_packet is not None
                    and self._data_packet.purpose == 'counter-body'):
                # Body-mode requests retain their existing byte loan on a
                # copy (2327's 120.024 -> 121.274 -> X27 122.203).
                # Repeating it is still IRS: only its taking word grants.
                self._retry_data(due)
                return
            self._next = Proposal(Kind.BODY, due, status=0x40, state=State.IRS_BREAKIN,
                                  purpose='counter-request')
            return
        if peer_raster and self.peer_phase is not None:
            due = self.breakin_due(due - self.lead)
        if self.peer_watch is not None:
            if not self._wants_turn(due, offered=self._invited()):
                self._recover_peer_turn(due)
                return
            # An offer is answered with the request in its slot whatever the
            # spacing or count of unanswered asks: K4MSU 80 m 12-10 299.763
            # offered c3 0x43 after four and drew five V27 instead.
            if not self._invited() and (self.next_offer_at is not None
                                        or self.breakin != 'stock' and self.peer_watch.attempts >= 4):
                if (self.managed_application and not self.app_done
                        and self.next_offer_at is not None and due >= self.next_offer_at):
                    pass  # Only an admitted actual key starts the renewed group.
                else:
                    self._recover_peer_turn(due)
                    return
            self._next = (Proposal(Kind.BODY, due, status=0x40, state=State.IRS_BREAKIN,
                                   peer_watch_generation=self.peer_watch.generation)
                          if self._invited() else
                          Proposal(Kind.WORD, due, word='Y27', state=State.IRS_BREAKIN,
                                   peer_watch_generation=self.peer_watch.generation))
        elif self._closing_turn(due):
            # Closing asks with a word in the peer's answer slot, and keeps
            # reading the peer's raster: a body request sat over K4MSU's own
            # shorts at 05:05Z 88.781.
            self._next = Proposal(Kind.WORD, due, word='Y27', state=State.IRS_BREAKIN,
                                  purpose='close-request')
        elif (self._invited() and self._held_answer is not None
              and self._held_answer.context['body'].late_decode and self._bytes_waiting()):
            # Row 43 permits a 0x00 data request (k0003 1488.986).
            # Choosing it for WS8EOC's late offer is local policy, not a
            # stock requirement to put waiting bytes in every request.
            if self.breakin == 'stock':
                self._counter_body(due)
            else:
                self._begin_data_turn(due, State.ISS_DATA_ACK)
        elif self._long_peer_open() and not self._invited():
            self._next = Proposal(Kind.WORD, due, word='Y27', state=State.IRS_BREAKIN)
        elif self.breakin == "y27":
            self._next = Proposal(Kind.WORD, due, word="Y27", state=State.IRS_BREAKIN)
        else:
            self._body(due, 0x40, State.IRS_BREAKIN)

    def _normal_offer_standing(self):
        """The last packet read was an offering normal. Energy heard under our
        own request since is no long raster: the request is owed on the
        normal's slots."""
        return (self._offer_unanswered is not None and self.peer_phase is not None
                and self.peer_phase.kind == Kind.NORMAL)

    def _invited(self):
        """The stock entry answers a long that offers the turn with the body
        request too: VA3ZTF keyed its Y27 body 3.431 after VE3KPG's c0 0x40
        robust-long (10-02 22:15Z 99.600), and KY2D 3.426 after N9VC's c2
        0x42 (k0003 1477.449). The gateway listens for it, not its next long.
        An offer stands until a packet that does not offer is read or the
        turn changes: copies under our own request go unread."""
        if self.breakin != 'stock':
            return False
        if self._offer_unanswered is not None:
            return True
        phase = self.peer_phase
        return (phase is not None and self._invited_at is not None
                and abs(self._invited_at - phase.onset) < self.fs // 10)

    def _requested_last(self):
        last = self.last
        return (last is not None and last.state == State.IRS_BREAKIN and not last.payload
                and (last.kind == Kind.WORD and last.word == 'Y27'
                     or last.kind == Kind.BODY and last.status == 0x40))

    def _heard_since_key(self):
        """(onset, read) of the peer burst heard after our last key, or None."""
        heard = self._peer_heard
        since = heard is not None and self.last is not None and heard[0] > self.last.stream_sample
        return heard if since else None

    def _repeating_source(self, incoming, slot):
        """A held word leaves the same source outstanding on the next copy."""
        if (self.breakin != 'stock' or incoming is None or not incoming.late_decode or slot is None
                or incoming.kind not in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                or abs(slot - incoming.stream_sample - self._answer_cycle(incoming)) > self.fs//20
                or self._last_take >= incoming.stream_sample
                or self.last is None or self.last.kind != Kind.WORD or self.last.current_slot_accepted
                or self.last.current_slot != incoming.stream_sample):
            return False
        current = self.pending.get(slot, {}).get('body')
        return (current is not None and not (current.provisional or current.weak or current.unexpected)
                and current.frame is None and current.kind == incoming.kind
                and current.header not in ('A', 'new')
                and bool(source_payload(incoming.frame.status, incoming.frame.data)))

    def _offer_open(self, onset):
        held = self._held_answer
        return (onset > self._last_take
                and not (held is not None and held.onset == onset and held.acknowledged))

    def _asks(self):
        """Whether a slot with nothing newer decoded owes the request: an
        offer read since our last key, or our request met by nothing heard at
        all, which asks again in the next slot (k0003 1533.338, 1535.188).
        A sender packet heard unread behind it draws our word instead."""
        # No tape shows a sender packet heard unread behind a request.
        heard = self._heard_since_key()
        offer = self._offer_unanswered
        if heard is not None and offer is not None and abs(heard[0] - offer) <= self.fs//10:
            return True
        # A held word releases no new source. A changed word or a request
        # can release the next packet even if we read its predecessor late.
        if (offer is not None and self._offer_open(offer)
                and (self.peer_phase is not None and self.peer_phase.onset == offer
                     or self._held_answer is not None and self._held_answer.onset == offer)
                and (heard is None or not heard[1])):
            return True
        return self._requested_last() and heard is None

    def _closing_turn(self, now):
        """Closing while the peer holds the ISS raster (a close resumed into its
        turn, K4MSU 05:05Z) or keys its long slots (K4SPB 05:11Z): our 0x20 waits
        for its grant. Any other close asks with the 0x40 body gateways grant."""
        return (self._closing_failure and self.state in (State.IRS_CLOSE, State.IRS_BREAKIN)
                and (self._close_resumed_in_peer_turn
                     or self._peer_holds_turn(now) and self.peer_phase.kind in (Kind.LONG, Kind.CHIRP)))

    def _peer_holds_turn(self, now):
        phase = self.peer_phase
        return (phase is not None and phase.generation == self._peer_generation
                and now - phase.onset <= 2 * phase.cycle)

    def _breakin_granted(self, reg):
        """Rows 22/26: WS8EOC 16:15Z grants bare Y27 51.885 with V27
        52.810, just as it grants a request carrying a body."""
        obs = reg.observation
        # Rows 22/26, WS8EOC-80 12-17 05:26Z: the placed V27 at
        # 211.560 answers our bare Y27 despite its low match. Its head
        # owns v13's slot; waiting for a whole-word read loses that slot.
        # No stock tape specifies a decoder confidence cutoff for grants.
        placed = (self.breakin == 'stock' and obs.placed and obs.symbols_read >= 20
                  and reg.outcome in (Registered.NEW, Registered.CONFIRMED,
                                      Registered.ENRICHED, Registered.EXTENDED))
        return (self._bare_word(obs) and obs.word == "V27"
                and (placed or not obs.provisional and not obs.weak)
                and self._requesting() and reg.responds_to == self.last.stream_sample
                and self._current_response(reg) and self._in_answer_slot(obs.stream_sample, self.last)
                and not obs.unexpected
                and self._on_peer_carrier(obs)
                and (not self._long_peer_open() or not obs.unexpected
                     and reg.outcome in (Registered.NEW, Registered.CONFIRMED,
                                         Registered.ENRICHED, Registered.EXTENDED)
                     and (obs.extent_s is not None and obs.extent_s >= .240
                          or obs.extent_s is None and (obs.word_span_supported or placed))))

    def _offered_turn_answer(self, reg, now):
        if not self._offered_grant(reg, now):
            return False
        # A V27 grant read after its slot was decided is taken all the same,
        # and no word answers it: the gateway keeps V27 a cycle apart while
        # it waits for the first packet, so V27 + 0.325 + 1.25 k is one raster
        # (K4MSU-80 12-10 09:12Z and 12-12 02:35Z, 35 copies each).
        return reg.observation.word == 'V27' or not self._decision_late(now, self._own_slot())

    def _offered_grant(self, reg, now):
        obs = reg.observation
        request = self._granted_request(reg)
        # Inference (no stock tape): does the gateway answer our v13 with X27?
        return (request is not None
                and (self._invited() and self.peer_phase is not None
                     and self.answer_at(self.peer_phase.onset, self.peer_phase.kind)
                     <= request.stream_sample
                 or self.breakin == 'stock' and not self._long_peer_open()
                 and (obs.word == 'V27' or request.purpose == 'gateway-irs'))
                and not self.reply_pending_before(self._own_slot(), now,
                                                  exclude_reply=self.last)
                and self.sends_data
                and request.status == 0x40
                and reg.peer_watch_generation is None
                and self._current_response(reg) and self._bare_word(obs)
                and (obs.word == 'V27' or obs.word == 'W27' and not obs.provisional)
                and not obs.weak and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.CONFIRMED,
                                    Registered.ENRICHED, Registered.EXTENDED)
                and self._in_answer_slot(obs.stream_sample, request)
                and self._on_peer_carrier(obs)
                and (obs.provisional
                     or obs.extent_s is not None and .240 <= obs.extent_s <= .50
                     or obs.extent_s is None
                     and (obs.word_span_supported or obs.symbols_read == 27)))

    def _empty_body_granted(self, reg):
        """V27 in the answer slot of any copy of our empty body, counter or
        request, with nothing but copies and empty normals keyed since.
        VE3KPG-80 12-20 06:04Z answered four copies of our counter V27 from
        92.165, each read after the next was decided."""
        obs = reg.observation
        body = self._emissions.get(reg.responds_to)
        return (body is not None and body.kind == Kind.BODY and body.status == 0x40
                and body.state in (State.ISS_GRANT, State.IRS_BREAKIN) and not body.payload
                and self.last is not None
                and all(p is body or not p.payload
                        and (p.kind == Kind.NORMAL and p.state == State.ISS_HOLD
                             or p.kind == Kind.BODY and p.status == 0x40 and p.state == body.state)
                        for at, p in self._emissions.items()
                        if body.stream_sample <= at <= self.last.stream_sample)
                and self._current_response(reg) and self._bare_word(obs)
                and obs.word == 'V27' and not obs.weak and not obs.unexpected
                and reg.outcome in (Registered.NEW, Registered.CONFIRMED,
                                    Registered.ENRICHED, Registered.EXTENDED)
                and self._in_answer_slot(obs.stream_sample, body)
                and self._on_peer_carrier(obs)
                and (obs.provisional and body is self.last
                     or not obs.provisional
                     and (obs.extent_s is not None and .240 <= obs.extent_s <= .50
                          or obs.extent_s is None
                          and (obs.word_span_supported or obs.symbols_read == 27))))

    def _on_peer_carrier(self, obs):
        """A word off the peer's packet carrier cannot grant. K4MSU 1116 170.352
        read 113 Hz off the gateway's chirps, one word symbol rate: its own V27,
        which the receiver now reads again on the lock."""
        packet = next((r.observation for r in reversed(self.events)
                       if r.observation.kind not in (Kind.WORD, Kind.SHORT)
                       and not r.observation.provisional), None)
        return (packet is None or abs(obs.cfo_hz - p4words.CARRIER_HZ.get(obs.word, 0.) - packet.cfo_hz)
                <= PEER_WORD_CFO_HZ)

    def _take_breakin_turn(self, reg, now):
        self.link_events.append(dict(event='turn', at=reg.observation.stream_sample,
                                     word=reg.observation.word, responds_to=reg.responds_to))
        due = self._turn_raster(now)
        if self.breakin == 'stock':
            self._begin_data_turn(due, grant_word=reg.observation.word,
                                  offered_body=Proposal(Kind.BODY, self.last.stream_sample,
                                                        status=0x40, state=State.IRS_BREAKIN))
        elif self.sends_data:
            self._begin_data_turn(due, word_yield=True, grant_word=reg.observation.word)
        else:
            self._advance(due)

    def _requesting(self):
        return (self.state == State.IRS_BREAKIN and self.last is not None
                and self.last.kind == Kind.WORD and self.last.word == "Y27")

    def _ack(self, obs):
        # U27 answers every short that announces a long, so it takes the
        # second of two such shorts as it took the first.
        if self._opening and self.ladder[self.index] == 7 and obs.word not in ('X27', 'Z27'):
            # K4MSU-80 12-10 17:28Z and 12-11 06:37Z: the callee answers v7
            # T27 until it keys X27 8.45 s after our first v7, whatever we send.
            return False
        return (self._advances(obs.word)
                or obs.word == 'U27' and self.ladder[self.index] >= 48)

    def train_root_for(self, proposal):
        if proposal.stream_sample in self._train_keyed:
            return self._train_keyed[proposal.stream_sample]
        if proposal.kind == Kind.SHORT and proposal.state == State.ISS_LADDER:
            if self._opening and proposal.value in (7, 38):
                return (self._train_root if proposal.repeat and self.last is not None
                        and self.last.value == proposal.value else proposal.stream_sample)
        if (proposal.kind == Kind.BODY and
                ((proposal.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                  and proposal.status == 0 and self._first_data and self._train_initial_data
                  and not self._word_yield
                  and self.counter == 0 and self._data_packet is None)
                 or (proposal.repeat and self._train_root is not None
                     and self._train_active and proposal.payload == self.outbox.inflight))):
            return self._train_root if proposal.repeat else proposal.stream_sample
        return None

    @staticmethod
    def _repeat_header(last):
        """A starts a new short or normal; every later copy carries B (K4MSU-80
        12-11 05:57Z v60 from 33.51 s, VE3KPG-40 12-13 16:33Z v45 from 65.97)."""
        return 'B' if last.kind in (Kind.SHORT, Kind.NORMAL) else last.header

    def _repeat_opening(self, now):
        if (not self._opening_repeat or not self._opening_wait
                or self.state != State.ISS_LADDER or self.last is None
                or self.last.kind != Kind.SHORT or self.last.value != 38
                or self._next is not None or self.pending or self._deferred is not None):
            return
        due = self.next_raster(now)
        if self._opening_end is not None and due >= self._opening_end:
            return
        self._next = replace(self.last, stream_sample=due, repeat=True,
                             header=self._repeat_header(self.last))

    def _train_expired(self, now, *, decision=True):
        if self._opening_wait:
            if (self._opening_end is not None and now >= self._opening_end
                    or self._opening_wall_end is not None
                    and self._wall_clock() >= self._opening_wall_end
                    or self.session_wall_end is not None
                    and self._wall_clock() >= self.session_wall_end):
                # Standing rule: the ten-slot opening wait is no stock
                # link-loss limit. Only the driver's undecoded cycles end it.
                self._opening_end = self._opening_wall_end = None
                return False
            return False
        if not self._train_active or self._train_root is None:
            return False
        cycle = round(self.timing.cycle_s*self.fs)
        self._train_elapsed = max(
            self._train_elapsed, (now-self._train_root)//cycle)
        if (self._train_wall_end is not None and self._wall_clock() >= self._train_wall_end
                or self.session_wall_end is not None
                and self._wall_clock() >= self.session_wall_end
                or now + (self.lead if decision else 0) >= self._train_root + 9*cycle):
            # Rows 34/46: a spent train releases the outstanding rung to its
            # ordinary repeats. No stock tape closes a link on it, and a peer
            # that still decodes keeps its word.
            self._train_active = False
            if self.peer_recent(now):
                return False
            if self.state in (State.ISS_DATA, State.ISS_DATA_ACK):
                self._exhaust_data(self.next_raster(now))
            return True
        if now + self.lead >= self._train_root + 8*cycle and not self._train_fallback:
            due = self._train_root + 8*cycle
            if (now + self.lead <= due and self._next is None
                    and self._waiting_ack is None and not self.pending
                    and not any(end > now for end in self._train_heads.values())):
                self._next = replace(self.last, stream_sample=due, repeat=True,
                                     header=self._repeat_header(self.last))
            self._train_fallback = True
        return False

    def _repeats_granted(self, frame):
        """Keying the grant ended the receive epoch and its duplicate ledger.

        A peer that missed the grant repeats the packet it answered, under the
        same counter, whatever its status bits or admitted extension; that
        repeat is control, not source delivered again. Anything the host would
        refuse still goes to the host.
        """
        status = frame.status
        if self._granted is None or not readable_source(status, frame.data):
            return False
        byte, data = self._granted
        granted = Status.from_byte(byte)
        source = source_payload(status, frame.data)
        return (bool(source) and status.counter == granted.counter
                and source == source_payload(granted, data))

    def _clean_long_up(self, obs):
        level = (obs.speedlevel or '').removeprefix('SL').removesuffix('-long')
        # Rows 39/9: VE3KPG-40 12-15 15:45Z answers c0/c1 SF8 longs
        # X27 then T27: ask up on the second distinct clean SF8, as for
        # SF16/normal long. S2 48.710–63.720's X/V/X/V/T is another
        # stock receiver's slower choice. Chirps climb by the same count:
        # WS8EOC 12-17 05:26Z took c1 with X27 at 117.862 and c2 with T27
        # at 121.612, and SL2 followed.
        if obs.kind == Kind.CHIRP:
            level = 'chirp'
        elif obs.kind != Kind.LONG or level not in ('2', '3', '4', '5', '6', '7', '8', '9', '10'):
            level = None
        if (level is None or obs.provisional or obs.weak or obs.unexpected or obs.late_decode):
            self._clean_long = None
            return False
        identity = obs.frame.status.byte, obs.frame.data
        previous = self._clean_long
        run = 1
        if previous is not None:
            form, last_identity, onset, count = previous
            if obs.stream_sample <= onset:
                return False
            # Row 39's run resets on form change or an unread intervening
            # slot; the interruption cadence is local policy without stock tape.
            if (form == level and obs.stream_sample - onset
                    <= round((self.timing.period(Kind.LONG) + self.response_late_s) * self.fs)):
                run = count + (identity != last_identity)
        self._clean_long = level, identity, obs.stream_sample, run
        if run < 2 or previous is not None and identity == previous[1]:
            return False
        # Rule 4 / row 9: above SL5 is local ladder policy, without stock
        # negotiation tape; never request an uncached next permutation.
        if level != 'chirp' and int(level) >= 5:
            from . import p4longrates
            return (self.normal_long and self.speed_ladder and int(level) < 10
                    and p4longrates.available(int(level) + 1))
        return True

    def _irs_trial_word(self, obs):
        """The plain word that takes the up-trial `obs` carries, if it is one."""
        trial = self._irs_trial
        if (trial is not None and obs.kind == Kind.LONG and obs.frame is not None
                and trial[:2] == (self._receive_epoch, obs.frame.status.counter)):
            return trial[2]
        return None

    def _key_irs_trial(self, proposal):
        # TRIAL27, S2 63-86 and VE3KPG-80 12-18 07:11Z 217.170-224.670:
        # after our T27 takes a long, the sender's next counter is the
        # trial, and only the plain word keyed before that T27 takes it.
        # The opposite word rejects it and the sender re-cuts the bytes
        # lower. Held T27s keep the saved word; any other word ends it.
        if proposal.kind != Kind.WORD:
            if proposal.state in ISS_TURN:
                self._irs_trial = None
        elif proposal.word != 'T27':
            self._irs_trial = None
        elif (self._register in ('X27', 'V27') and proposal.ack_identity is not None
                and (proposal.ack_identity in self._sf8_acks
                     or self._clean_long is not None
                     and self._clean_long[1] == proposal.ack_identity)):
            self._irs_trial = (self._receive_epoch, (proposal.ack_identity[0]+1) & 3,
                               self._register)

    def _accepted_answer(self, obs, pending, *, checked=False):
        status = obs.frame.status
        identity = status.byte, obs.frame.data
        if obs.kind == Kind.BODY and status.protocol == 1:
            # Row 48's X27 is independent of the preceding data register.
            return Proposal(Kind.WORD, self.answer_at(obs.stream_sample, Kind.BODY),
                word='X27', ack_identity=identity, state=State.IRS_CLOSE,
                receive_epoch=pending['receive_epoch'], source_root=pending['source_root'],
                accepted_target=obs.stream_sample, current_slot=obs.stream_sample)
        # Row 22: an associated empty request owns the same grant as one
        # carrying source (K4MSU-80 05:28Z 100.356, k0003 1488.986).
        if not (status.protocol in (0, 3) or status.protocol == 2 and (
                obs.kind in (Kind.LONG, Kind.CHIRP)
                or obs.kind == Kind.NORMAL and self._watch_recovery
                or obs.kind == Kind.BODY and (source_payload(status, obs.frame.data)
                    or pending.get('peer_handover') or pending.get('offer_request')))):
            return None
        request = pending.get('offer_request') or self._takes_granted_turn(obs, pending)
        up = self._clean_long_up(obs)
        # Row 43 / rule 2: taking the offered turn precedes a form request.
        register = self._probe_resume_register or self._register
        word = None if request else self._irs_trial_word(obs)
        if word is None:
            down = (checked and obs.kind == Kind.LONG and obs.sf8
                    and self._same_untaken_copy(obs) and not obs.late_decode
                    and register not in ('W27', 'Z27')
                    and (self._last_ack is None or identity != self._last_ack[0]))
            word = ack_word(register, 'request' if request else 'down' if down
                            else 'up' if up else 'taken')
        if (self._last_ack is not None
                and identity == self._last_ack[0]
                and self._last_ack[1].kind == Kind.WORD
                and (self._last_ack[1].receive_epoch == pending['receive_epoch']
                     # Rows 22/26 / WS8EOC-80 12-16 14:56Z: a repeated
                     # request still owes V27 across the epoch its grant opened.
                     or obs.kind == Kind.BODY and self._last_ack[1].purpose == 'peer-grant'
                     and self._last_ack[1].receive_epoch == pending['receive_epoch'] - 1)):
            # Rule 3 / row 35b, WS8EOC-80 12-17 14:14:47Z: a sender
            # that missed V27/T27 still needs that word on the same packet.
            word = self._last_ack[1].word
        word = self._probe_normal_short(obs, word, request, checked)
        reason = 'turn body' if request else None
        return Proposal(Kind.WORD, self.answer_at(obs.stream_sample, obs.kind),
            word=word, ack_reason=reason, ack_identity=identity, state=State.IRS_ANSWER,
            receive_epoch=pending['receive_epoch'], source_root=pending['source_root'],
            accepted_target=obs.stream_sample, current_slot=obs.stream_sample)

    @staticmethod
    def _probe_fields(obs):
        level = obs.speedlevel or (obs.form.split('/')[-1] if obs.form and '/SL' in obs.form else None)
        if level is None and obs.kind == Kind.NORMAL and obs.frame is not None:
            level = {40: 'SL5', 84: 'SL6', 128: 'SL8', 172: 'SL9/10'}.get(len(obs.frame.data))
        return dict(form=obs.form or obs.kind, SL=level,
            counter=obs.frame.status.counter if obs.frame is not None else
                    short_counter(obs.value) if obs.value is not None else None,
            status=f'0x{obs.frame.status.byte:02x}' if obs.frame is not None else None,
            header=obs.header, value=obs.value, word=obs.word)

    def _probe_normal_short(self, obs, word, request, checked):
        if not self.probe_t27_normal_short:
            return word
        identity = obs.frame.status.byte, obs.frame.data
        if self._probe_short_answer == (obs.stream_sample, identity):
            return 'T27'
        clean = (checked and obs.kind == Kind.NORMAL and not obs.provisional and not obs.weak
                 and not obs.unexpected and not obs.late_decode)
        if not clean:
            self._probe_short_run = None
            return word
        form = obs.form or obs.speedlevel or len(obs.frame.data)
        previous = self._probe_short_run
        count = 1
        if previous is not None:
            last_form, last_identity, onset, count = previous
            if obs.stream_sample <= onset:
                return word
            if (form != last_form or obs.stream_sample - onset
                    > round((self.timing.cycle_s + self.response_late_s) * self.fs)):
                count = 1
            else:
                count += identity != last_identity
        self._probe_short_run = form, identity, obs.stream_sample, count
        if (self._probe_short_used or count != 2 or request or word == 'Y27'
                or self._register == 'T27'):
            return word
        # Row 17 has no SCS sender tape. This opt-in, once-per-link probe
        # takes the second clean short under rule 3 in its rule-1 answer slot;
        # preserve the ordinary answer's parity afterward. Log three further
        # checked peer packets; that observation bound is untaped policy.
        self._probe_short_used = True
        self._probe_short_answer = obs.stream_sample, identity
        self._probe_resume_register = word
        self._probe_short_next = 3
        self.link_events.append(dict(event='row17-probe', at=obs.stream_sample,
            **(self._probe_fields(obs) | dict(word='T27', normal_word=word))))
        return 'T27'

    def _takes_granted_turn(self, obs, pending):
        """The data body in the answer slot of our own 0x40 body, which handed
        its sender the turn, draws V27 (k0003 1460.937 and 1461.861, 1473.710
        and 1474.634). The called station's opening body draws X27 (1456.911)."""
        last = self.last
        return (obs.kind == Kind.BODY and last is not None and last.kind == Kind.BODY
                and last.status == 0x40 and not last.payload and last.state == State.ISS_GRANT
                and pending.get('responds_to') == last.stream_sample
                and bool(source_payload(obs.frame.status, obs.frame.data)))

    def _hold_answer(self, obs, answer, pending):
        held = self._held_answer
        if (held is not None and held.answer.receive_epoch == self._receive_epoch
                and obs.stream_sample <= held.onset):
            return answer
        self._cancel_deferred('new accepted context')
        self._accepted_proposal = None
        if (self._next is not None and self._next.accepted_target is not None
                and self._next.accepted_target < obs.stream_sample):
            self._next = None
        # Rule 3 / row 34, K4MSU 12-15 22:25Z: a late repeat of the
        # already-taken c0 cannot take the unread c1 with another changed word.
        taken = (answer.ack_identity is not None and self._last_ack is not None
                 and answer.ack_identity == self._last_ack[0]
                 and answer.receive_epoch == self._last_ack[1].receive_epoch)
        # Row 35b: a missed reply to a copy cannot undo the word already
        # keyed for that short (WS8EOC-40 12-30 v13/B 106.576–114.076).
        copy = taken or (self.breakin == 'stock' and obs.kind == Kind.SHORT
                         and self._taken_short(obs.value))
        self._held_answer = HeldAnswer(obs.kind, obs.stream_sample, answer,
                                      dict(pending), self._peer_generation,
                                      acknowledged=taken, copy=copy)
        return answer

    def chirp_follows(self, obs):
        """An open robust burst after a held v5/v53/v55 is that short, not a LONG.

        K4MSU 11-21 59.758 and 66.008, K4MSU 11-16 69.754: every provisional
        LONG after one of these controls expired and reads offline as the
        short again; none has been confirmed there. Holding the answer for
        its span skipped two slots each time. Nor is a normal that opens at
        no coherence: WS8EOC 11-25 13:47Z read 0.084 at 128.553 and 0.090 at
        129.775 and moved the held answer off its raster each time, while a
        real VE3KPG 11-25 14:05Z normal at 34.746 registered at 0.101. A chirp
        registers at 0.000 before its header is read, the greeting chirp
        WS8EOC sent at 42.265 on 11-25 13:24Z among them, so it still holds."""
        return (obs.provisional and obs.frame is None and self.holds_chirp_step()
                and (obs.kind == Kind.LONG
                     or obs.kind == Kind.NORMAL and obs.coherence < WEAK_COHERENCE))

    def holds_chirp_step(self):
        held = self._held_answer
        return (held is not None and held.kind == Kind.SHORT
                and held.generation == self._peer_generation
                and LADDER_MEANING.get(held.answer.peer_control) == 'SL1 chirp next')

    def _cancel_data_advance(self):
        # A late refinement cannot restore data after close has taken over.
        if (self._next is not None and self._next.state in
                (State.ISS_LADDER, State.ISS_DATA, State.ISS_DATA_ACK, State.ISS_HOLD)):
            self._next = None
        self._data_ahead = self._ladder_exit = None

    def _take_peer_close(self, obs):
        """Retain the stock close reply until its physical key commits."""
        self._cancel_data_advance()
        self._requeue()
        self._clear_ack_wait()
        self._cancel_deferred('peer close')
        self.pending.clear()
        self._speculative.clear()
        self._accepted_proposal = None
        self._blocked_redue = False
        self._opening = self._opening_wait = False
        self._ladder_head_onset = None
        self._gateway_listen = None
        self._closing_failure = False
        self._close_pending = None
        self.close_context = None
        self.state = State.IRS_CLOSE
        self._peer_cycle = self.timing.period(Kind.SHORT)
        self._peer_close_reply = self._next = Proposal(
            Kind.WORD, self.answer_at(obs.stream_sample, Kind.SHORT),
            word='V27' if obs.value == 37 else 'X27', state=State.IRS_CLOSE,
            purpose='peer-close' if obs.value == 37 else 'peer-close-prefix',
            peer_control=obs.value, responds_to=obs.stream_sample)

    def _hold_control(self, reg, proposal):
        obs = reg.observation
        root = self._source_root(reg)
        self._control_roots[obs.stream_sample] = root
        proposal = replace(proposal, receive_epoch=self._receive_epoch, source_root=root,
                           accepted_target=obs.stream_sample, current_slot=obs.stream_sample)
        self._hold_answer(obs, proposal, dict(body=obs, accepted=True,
            receive_epoch=self._receive_epoch, source_root=root, responds_to=reg.responds_to))
        return proposal

    @staticmethod
    def _acks_unread(word, kind):
        """Whether a word could acknowledge a packet of this kind (U27 is the 1002 NAK)."""
        return word in ('X27', 'V27') or kind == Kind.LONG and word == 'T27'

    def _overtaken(self, proposal, obs):
        if (self._opening_wait and self._opening_repeat
                and proposal.kind == Kind.SHORT and proposal.value == 38):
            return (obs.stream_sample <= proposal.stream_sample
                    < self.answer_at(obs.stream_sample, obs.kind))
        if proposal.purpose == 'repeat-request':
            return (obs.kind in (Kind.LONG, Kind.CHIRP) and obs.stream_sample <= proposal.stream_sample
                    < self.answer_at(obs.stream_sample, Kind.LONG))
        return (proposal.ack_identity is None and proposal.peer_control is not None
                and not proposal.current_slot_accepted and obs.frame is None
                and abs(proposal.stream_sample-self.answer_at(obs.stream_sample, obs.kind))
                <= self.fs//10
                and self._acks_unread(proposal.word, obs.kind))

    def _held_proposal(self, due, incoming=None, *, slot=None, log=True):
        """Answer this slot's checked packet, or repeat the word last keyed."""
        held = self._held_answer
        if slot is None and incoming is not None:
            slot = incoming.stream_sample
        kind = incoming.kind if incoming is not None else held.kind if held else Kind.BODY
        source = held.context.get('body') if held is not None else None
        current = self.pending.get(slot, {}) if slot is not None else {}
        checked = (current.get('body') if current.get('accepted')
            and current.get('receive_epoch', self._receive_epoch) == self._receive_epoch else None)
        if (checked is None and source is not None and held.context.get('accepted')
                and (slot is None or abs(slot-source.stream_sample) <= self.fs//10)):
            checked = source
        same = (source is not None and checked is not None and (
            source.frame is not None and checked.frame is not None
            and (source.frame.status.byte, source.frame.data)
                == (checked.frame.status.byte, checked.frame.data)
            or source.kind == checked.kind == Kind.SHORT and source.value is not None
                and source.value == checked.value))
        verified = (same and not (checked.provisional or checked.weak or checked.unexpected)
            and abs(self.answer_at(checked.stream_sample, checked.kind)-due) <= self.fs//10)
        deferred = self._deferred
        if (held is not None and deferred is not None and deferred[0] == held.onset
                and deferred[1].get('receive_epoch', self._receive_epoch) == self._receive_epoch
                and deferred[1].get('current_slot_accepted')
                and deferred[1].get('current_slot') is not None
                and abs(self.answer_at(deferred[1]['current_slot'], held.kind)-due)
                    <= self.fs//10):
            verified = True
            slot = deferred[1]['current_slot']
        elif verified and slot is None:
            slot = checked.stream_sample
        unread_take = (held is not None and self._read_unacknowledged()
            and held.answer.kind == Kind.WORD and held.answer.word != 'Y27' and not verified)
        if unread_take and self._repeating_source(source, slot):
            return replace(held.answer, stream_sample=due, current_slot=slot, current_slot_accepted=False)
        if (unread_take and deferred is not None
                and due >= deferred[1]['due']-self.fs//10):
            self._cancel_deferred('slot packet not verified as the same repeat')
        # Rule 1: even an owed read cannot answer on an earlier packet's slot.
        # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
        # rolled/deferred fallback paths also need this slot's checked packet;
        # an owed receipt alone cannot take an unread slot through hold_slot.
        if (held is None or held.context.get('deferred_cancelled')
                or unread_take
                or held.answer.receive_epoch != self._receive_epoch
                or held.generation != self._peer_generation
                or due < self.answer_at(held.onset, held.kind) - self.fs//10):
            # A BODY request/grant left a WORD clock. The checked data receipt
            # now owns reception, even when it cannot take this slot. Keep
            # its packet clock (recording C, 8371724). A checked short also
            # establishes packet reception: holding V27 instead of its unkeyed
            # take must not restore a WORD clock (WS8EOC 09:17Z, 23.185).
            # An older WORD slot hold alone proves no packet phase.
            packet_hold = (unread_take and self.last is not None
                and (held.kind == kind == Kind.SHORT
                     or held.kind in DATA_KINDS and self.last.kind == Kind.BODY))
            purpose = 'slot-hold' if packet_hold else 'repeat-request'
            answer = Proposal(Kind.WORD, due, word=self._register, state=State.IRS_ANSWER,
                              purpose=purpose, current_slot=slot, current_slot_accepted=False,
                              receive_epoch=self._receive_epoch)
            if log:
                self._log_answer('repeat-request', slot, answer, repeat=True)
            return answer
        answer = replace(held.answer, stream_sample=due, current_slot=slot,
                         current_slot_accepted=bool(verified))
        source = held.context['body']
        # Rows 34/36: an unread data slot cannot take an earlier announcement.
        owed = self._read_unacknowledged() and not (
            source.kind == Kind.SHORT and kind in DATA_KINDS)
        if owed and source.kind == Kind.SHORT:
            # Rule 3 / rows 33-38: a decoded short owes its taking word,
            # including row 38's position. Carrying it past a missed slot
            # is local recovery policy; no stock late-decoder tape exists.
            return replace(answer, current_slot=slot if slot is not None else held.onset,
                           current_slot_accepted=bool(verified))
        # Control replies have no read identity, but cannot own an unread data slot.
        retain = (owed
            or answer.peer_control is not None and kind not in DATA_KINDS
            or source.frame is not None and (
            source.frame.status.protocol == 2 and source.frame.data
            or self.close_context is not None or held.context.get('watch_recovery')))
        if not retain:
            answer = replace(answer, ack_identity=None, purpose='repeat-request', peer_control=None)
        if not owed:
            answer = replace(answer, word=self._register)
        elif answer.ack_reason != 'turn body':
            answer = replace(answer, word=self._irs_trial_word(source)
                             or ack_word(self._register, 'taken'))
        if answer.purpose == 'repeat-request':
            answer = replace(answer, ack_reason=None)
        if log and answer.ack_identity is not None:
            self._log_answer('acked-repeat', slot if slot is not None else held.onset,
                             answer, repeat=True)
        return answer

    def _read_unacknowledged(self):
        held = self._held_answer
        return (held is not None and held.answer.receive_epoch == self._receive_epoch
                and held.generation == self._peer_generation and not held.acknowledged
                # Rows 33-38: a control receipt owes an answer, not data credit.
                and (held.answer.ack_identity is not None
                     or held.answer.peer_control is not None))

    def _decision_late(self, now, due):
        # The instant and the due may be timed from two reads of one packet,
        # which place its onset some samples apart.
        return now + self.lead > due + self.fs//1000

    def _past(self, now, due):
        # A zero lead decides at the due itself, which is still keyable.
        return now > due - (self.lead > 0)

    def _answer_cycle(self, obs):
        phase = self.peer_phase
        if phase is not None and phase.kind == obs.kind and phase.onset == obs.stream_sample:
            return phase.cycle
        return round(self.timing.period(obs.kind) * self.fs)

    def _defer(self, sample, pending, due):
        """Answer a CRC-valid frame decoded after its instant one peer cycle later."""
        self._decided.add(sample)
        self._dropped.discard(sample)
        later = due + self._answer_cycle(pending['body'])
        self._deferred = sample, dict(pending, due=later, fallback=True,
                                     current_slot=None, current_slot_accepted=False)
        self.link_events.append(dict(event='answer-deferred', at=sample, due=later,
                                     kind=pending['body'].kind))

    def _answer_in_slot(self, due, now):
        slack = self.fs // 10
        if (self._next is not None and not self._past(now, self._next.stream_sample)
                and abs(self._next.stream_sample - due) <= slack):
            return True
        if self._deferred is not None:
            pending = self._deferred[1]
            answer_due = pending['due']
            if (abs(answer_due - due) <= slack and not self._past(now, answer_due)
                    and now >= answer_due - self.lead
                    - round(self.timing.period(pending['body'].kind) * self.fs) // 2):
                return True
        return any(sample not in self._decided and pending.get('accepted')
                   and (incoming := pending.get('body')) is not None
                   and (answer_due := self.answer_at(sample, incoming.kind))
                   <= now + self.lead and not self._past(now, answer_due)
                   and abs(answer_due - due) <= slack
                   for sample, pending in self.pending.items())

    def _opening_owns_answer(self, due):
        return any((opening := pending.get('opening_span')) is not None
                   and opening.stream_sample <= due
                   < opening.stream_sample + round(opening.extent_s * self.fs)
                   for pending in self.pending.values())

    def _long_owns_answer(self, due):
        """A long packet or measured opening owns its receive span."""
        return self._opening_owns_answer(due) or any(sample not in self._decided
                   and (incoming := pending.get('body')) is not None
                   and incoming.kind in (Kind.LONG, Kind.CHIRP)
                   and sample <= due < self.answer_at(sample, Kind.LONG)
                   for sample, pending in self.pending.items())

    def _unread_opening_body(self):
        """We hold a repeat word for an opening body no answer of ours has acked."""
        return (self.state == State.ISS_LADDER and self.first_body
                and (self._opening or self._opening_hold is not None)
                and self.last is not None and self.last.kind == Kind.WORD
                and self.last.purpose == 'repeat-request')

    def _unread_opening_breakin(self):
        """A requested opening repeat whose packet form is still unknown."""
        return (self.state == State.ISS_LADDER and self._opening and self.first_body
                and self._opening_unread_head is not None
                and self.last is not None and self.last.purpose == 'repeat-request')

    def _repeating_opening_breakin(self):
        """Our repeat word stands for an opening break-in whose form is still unknown."""
        return (self.state == State.ISS_LADDER and self._opening and self.first_body
                and self._opening_breakin_head is not None
                and self.last is not None and self.last.kind == Kind.WORD
                and self.last.purpose == 'repeat-request')

    def _owes_opening_answer(self):
        return (self.state == State.ISS_LADDER and self._opening and self.first_body
                and self._opening_answer_head is not None
                and self.last is not None and self.last.kind == Kind.WORD
                and self.last.purpose == 'repeat-request')

    def _v27_run_turn(self, reg, now):
        """Two peer V27s on our standing word's answer raster hand us the turn.

        KO4HJO 1117 30.358-46.609: the gateway left its unread greeting and
        keyed V27 on our repeat word's raster every cycle. K4MSU 1116 129.107
        and KO4HJO 1027 184.112: a gateway that grants our Y27 keys V27 on its
        raster every cycle until our data comes, though no single one of them
        may show its span. A peer packet in between is a peer still sending."""
        obs = reg.observation
        opening = self._repeating_opening_breakin() or self._owes_opening_answer()
        if self.breakin == 'stock' or not (opening or self._requesting()
                                         and self._long_peer_open()):
            return False
        anchors = ([e for e in self._emissions.values()
                    if e.kind == Kind.WORD and e.purpose == 'repeat-request']
                   if opening else [self.last])
        if (not self._bare_word(obs) or obs.word != 'V27' or obs.provisional or obs.weak
                or not opening and obs.unexpected
                or reg.outcome in (Registered.EXPIRED, Registered.DUPLICATE)
                or not self._on_peer_carrier(obs)
                or not any(self._in_answer_slot(obs.stream_sample, e, repeated=True)
                           for e in anchors)):
            return False
        if not opening and self._breakin_granted(reg):
            return False
        prior = self._v27_run
        if prior is not None and abs(obs.stream_sample - prior) < self.fs//10:
            return opening
        self._v27_run = obs.stream_sample
        cycle = round(self.timing.cycle_s*self.fs)
        if prior is None or abs(obs.stream_sample - prior - cycle) > round(.035*self.fs):
            return opening
        if not opening:
            self._take_breakin_turn(reg, now)
            return True
        self._opening = False
        self._opening_unread_head = self._opening_breakin_head = None
        self._opening_answer_head = None
        self.ladder = self._payload_ladder
        self.index = 0
        self.link_events.append(dict(event='turn', at=obs.stream_sample, word=obs.word,
                                     responds_to=reg.responds_to))
        self._take_word_turn(self._turn_raster(now), obs.word)
        return True

    def _request_standing(self, answers=False):
        """Our request is the last packet keyed, or stands behind the words we
        keyed since (WS8EOC-40 12-12 20:34Z: request 18.186, V27 to a
        CRC-failed normal 20.686, the gateway's grant V27 21.610); with
        `answers`, behind answer words too (WS8EOC-80 12-12 04:48Z: request
        28.187, V27 29.437, the run from 30.361)."""
        for at in sorted(self._emissions, reverse=True):
            p = self._emissions[at]
            if (p.kind == Kind.WORD and p.word == 'Y27'
                    or p.kind == Kind.BODY and p.status == 0x40 and not p.payload):
                return p if p.state == State.IRS_BREAKIN else None
            if p.kind != Kind.WORD or p.state != State.IRS_BREAKIN and not answers:
                return None
        return None

    def held_answer(self, due):
        """An answer slot whose packet is unread when it falls due is still
        keyed: a receiver that reads nothing keys its previous word again
        (turn table row 34: k0078b 1605.36, V27 x30), and a requester whose
        request the peer has not answered asks again (row 30: mon 4128.498 ->
        4129.747)."""
        if (self.state not in (State.IRS_ANSWER, State.IRS_BREAKIN) or self.last is None
                or self.close_context is not None or self._closing_failure):
            return None
        if (self._offer_unanswered is not None and self._asks()
                and self._held_answer is not None and self._held_answer.context['body'].late_decode):
            # Row 43, WS8EOC-80 77.865: the key guarantee owes the
            # same request body as the deferred decision, never a plain ACK.
            self._break_in(due, peer_raster=False)
            return self._next
        for sample, pending in self.pending.items():
            if (abs(due-self.answer_at(sample, Kind.BODY)) <= self.fs//10
                    and self._heard_counter(sample, pending.get('word'))):
                # Rows 28/29: answer the counter on its own raster.
                self._answer_heard_counter(due, sample)
                return self._next
        request = self._request_standing() if self.state == State.IRS_BREAKIN else None
        if request is not None and request.kind == Kind.BODY:
            # Row 43's standing request keeps its slot. An own-slot receipt
            # cannot replace that request with a taking word and lose its
            # grant clock (K4MSU 12-16 00:53Z, 2761668 -> 3030382).
            self._body(due, 0x40, State.IRS_BREAKIN)
            return self._next
        held = self._held_answer
        body = held.context.get('body') if held is not None else None
        selected = self._next
        if (selected is not None and selected.kind == Kind.WORD
                and self._accepted_proposal is not None and self._accepted_proposal[0] is selected
                and selected.stream_sample == due and selected.current_slot is not None
                and selected.current_slot_accepted
                and selected.receive_epoch == self._receive_epoch and body is not None
                and self.answer_at(selected.current_slot, body.kind) == due):
            # The slot's checked packet already selected this answer; this
            # is not the row-34 bootstrap of an unread slot.
            return selected
        if (held is not None and not held.context.get('deferred_cancelled')
                and held.answer.kind == Kind.WORD
                and held.generation == self._peer_generation
                and held.answer.receive_epoch == self._receive_epoch
                and held.context.get('accepted') and body is not None
                and not (body.provisional or body.weak or body.unexpected)
                and (body.frame is not None or body.kind == Kind.SHORT and body.value is not None)
                and abs(due-self.answer_at(held.onset, held.kind)) <= self.fs//10):
            # Row 34 applies only without a read: this checked packet owns
            # this exact slot, not a later slot offered to its held receipt.
            self._next = replace(held.answer, stream_sample=due,
                current_slot=held.onset, current_slot_accepted=True)
            self._accepted_proposal = (self._next, held.onset, dict(held.context),
                                       held.generation)
            return self._next
        if self._peer_grant_request is not None:
            # Rows 22/26, K4MSU-20m 12-15 20:33Z: a fallback V27 still grants
            # this request; its first v13 follows the grant by 0.325 seconds.
            self._next = Proposal(Kind.WORD, due, word='V27', state=State.IRS_ANSWER,
                                  purpose='peer-grant', current_slot=self._peer_grant_request)
            return self._next
        word = 'Y27' if request is not None else self._register
        self._next = Proposal(Kind.WORD, due, word=word, state=self.state,
                              purpose='repeat-request', current_slot_accepted=False,
                              receive_epoch=self._receive_epoch)
        return self._next

    def _standing_v27_turn(self, reg, now):
        """A peer keying bare V27 in two slots running, each behind a word of
        ours, has yielded the turn: R is V27 after a grant (3d), and on tape
        V27 heard by a station that has just keyed a word is a grant. The
        granted side keys v13 0.32-0.33 s later and runs the idle rungs, or
        its own ladder with bytes waiting (k0003 1483.060-1488.061). K4MSU-80
        12-11 23:26Z stood V27 for 34 s behind our repeat words and we answered
        each with V27. A V27 behind a packet of ours is a receiver's register. Receiving,
        with bytes to send or a standing request, the run hands us the turn as
        well (WS8EOC-80 12-12 04:48Z stood V27 35 times behind our words,
        unanswered). The other
        break-in policies keep `_v27_run_turn`."""
        obs = reg.observation
        if (self.breakin != 'stock' or obs.kind != Kind.WORD or obs.word != 'V27' or not self._bare_word(obs)
                or obs.weak or reg.outcome in (Registered.EXPIRED, Registered.DUPLICATE)):
            return False
        last = self.last
        # V27 standing behind our request grants it as V27 at its slot does
        # (3d: a request arrives, V27 grants).
        asked = self._request_standing(answers=True)
        # V27 in a bare request's answer slot is the grant, as V27 0.92 s
        # after a body request is (k0054b 1793.336, k0049 1649.31, S2 7.788),
        # which the offered turn's answer takes with its own guards. Its last
        # symbol lands 75 ms before the granted side's v13, so the short keys
        # on the provisional read. VE3KPG-40 12-12 19:08Z answered our bare
        # Y27 at 53.192 so at 54.118 and stood V27 through ten slots of ours
        # left empty. A gateway packet due in the slot keeps it.
        granted = (asked and last.kind == Kind.WORD and self.state == State.IRS_BREAKIN
                   and self.sends_data and self._bytes_waiting() and not self.app_done
                   and self._deferred is None and not any(
                       abs(onset - obs.stream_sample) < self.fs//10 for onset in self.pending)
                   and self._in_answer_slot(obs.stream_sample, last))
        if obs.provisional and not granted:
            return False
        # Receiving, a word must show its whole span to stand in a run.
        receiving = granted or (
            self.state in (State.IRS_ANSWER, State.IRS_BREAKIN)
            # Rows 18/26/46: a granted empty requester still owes v13 and
            # idle rungs (K4MSU 00:53Z).
            and self.sends_data and (asked or self._bytes_waiting()) and not self.app_done
            and (obs.extent_s is not None and obs.extent_s >= .240
                 or obs.extent_s is None
                 and (obs.word_span_supported or obs.symbols_read == 27)))
        if (last is None or not (asked or last.kind == Kind.WORD and last.word != 'Y27')
                or not (self.state == State.ISS_LADDER or receiving)
                or self.close_context is not None or self._closing_failure):
            self._peer_v27 = None
            return False
        target = self._emissions.get(reg.responds_to)
        # Rows 26/46: K4MSU 20:23Z's V27 run answers the standing
        # body request across unkeyed slots, on that request's answer raster.
        if (target is None and asked and receiving
                and self._in_answer_slot(obs.stream_sample, asked, repeated=True)):
            target = asked
        if (asked and receiving and not granted
                and (target is None
                     or target is not asked and (target.kind != Kind.WORD or target.word == 'Y27')
                     or not self._in_answer_slot(obs.stream_sample, target, repeated=target is asked)
                     or not self._control_v27_qualifies(reg))
                and not self._rephase_counter_requests(obs)):
            return False
        prior, self._peer_v27 = self._peer_v27, obs.stream_sample
        cycle = round(self.timing.cycle_s*self.fs)
        # Rows 26/46: associated V27 answers retain a standing request
        # across skipped slots (WS8EOC 15:41Z). No stock tape sets a gap cap.
        gap = obs.stream_sample - prior if prior is not None else 0
        slots = max(1, round(gap / cycle)) if asked and receiving else 1
        if not granted and (prior is None
                            or abs(gap - slots*cycle) > round(.035*self.fs)):
            return False
        if obs.provisional:
            self._speculative[obs.stream_sample] = (self.state, self.index, self.repeats)
        self._peer_v27 = None
        self.link_events.append(dict(event='turn', at=obs.stream_sample, word=obs.word,
                                     responds_to=target.stream_sample if target is not None else reg.responds_to,
                                     first=prior))
        self._opening = False
        self._opening_unread_head = self._opening_breakin_head = None
        self._opening_answer_head = self._opening_hold = None
        self._held_v27_run.clear()
        self._held_v27_pending = self._deferred = None
        self._held_answer = self._accepted_proposal = None
        self.ladder = self._payload_ladder
        self.index = 0
        due = self._turn_raster(now)
        if self.sends_data and self._bytes_waiting():
            # As after a granted request: v13, v60, then the long.
            self._begin_data_turn(due, grant_word=obs.word, offered_body=Proposal(
                Kind.BODY, last.stream_sample, status=0x40, state=self.state))
            return True
        self._confirm_request_loan()
        self._turn_body, self._turn_values = last, (idle_open(last),)
        self.state = State.ISS_LADDER
        self._short(due, 0)
        return True

    def _rephase_counter_requests(self, obs):
        # Rows 26/46 / WS8EOC-80 12-18 16:45Z 81.560, 82.810: a whole V27
        # off every answer slot of our unanswered counter requests is the
        # receiver's run, flagged unexpected for that reason. Its sender slot
        # is V27 + .325; requests kept on our raster covered each of its words.
        if (self.state != State.IRS_BREAKIN or self._counter_raster is None
                or obs.provisional or obs.extent_s is None or obs.extent_s < .240):
            return False
        gap = self.timing.after_their_word(Kind.BODY)
        self._counter_raster = self.answer_origin(obs.stream_sample) + round((gap-self.t[Kind.BODY])*self.fs)
        return True

    def _take_word_turn(self, due, word):
        self._confirm_request_loan()
        if not self.sends_data:
            self._advance(due)
        elif self._bytes_waiting():
            self._begin_data_turn(due, word_yield=True, grant_word=word)
        elif self._closing_failure or self.app_done or self._handback_attempted:
            # A failing or finished session closes; one hand-back per turn.
            self._data(due)
        else:
            self._body(due, 0x40, State.ISS_HANDBACK)
            self._hold_until = due + round(4*self.timing.cycle_s*self.fs)

    def _in_run_cadence(self, obs):
        """A V27 on the cadence of the run we took the turn from, before that
        run breaks. WS8EOC 11-25 13:47Z kept its V27s at our key + 0.93 for 14 s
        past the 24th copy: the answer slot of whatever we key next, so none of
        them answers it."""
        cadence = self._run_cadence
        if cadence is None or obs.word != 'V27':
            return False
        late = (obs.stream_sample - cadence) % round(self.timing.cycle_s*self.fs)
        return min(late, round(self.timing.cycle_s*self.fs) - late) <= round(.035*self.fs)

    def _follow_run_cadence(self, reg):
        obs = reg.observation
        cadence = self._run_cadence
        if (cadence is None or obs.provisional or obs.weak or obs.unexpected
                or reg.outcome in (Registered.EXPIRED, Registered.DUPLICATE)
                or obs.stream_sample <= cadence + self.fs//10):
            return
        if (obs.word == 'V27' and self._in_run_cadence(obs)
                and obs.stream_sample - cadence <= round(1.285*self.fs)):
            self._run_cadence = obs.stream_sample
        elif (obs.word == 'V27' and self._in_run_cadence(obs)
              or obs.kind == Kind.WORD and obs.word is not None
              and reg.responds_to in self._emissions
              or obs.kind != Kind.WORD and obs.frame is not None):
            # A missed copy, another word answering us or a read packet ends
            # the run; evidence the rest of observe rejects does not.
            self._run_cadence = None

    def _gateway_irs_request(self, obs, now):
        self._turn_raster(now)
        self._body(self._own_slot(), 0x40, State.IRS_BREAKIN)
        self._next = replace(self._next, purpose='gateway-irs')

    def _control_v27_qualifies(self, reg):
        """Word evidence stays valid across repeats of our held control ACK."""
        obs = reg.observation
        return (self._bare_word(obs) and obs.word == 'V27'
                and not obs.provisional and not obs.weak and not obs.unexpected
                and reg.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)
                and self._current_response(reg) and self._on_peer_carrier(obs)
                and (obs.extent_s is not None and obs.extent_s >= .240
                     or obs.extent_s is None
                     and (obs.word_span_supported or obs.symbols_read == 27)))

    def _revalidate_control_request(self, refinement=None):
        proposal = self._next
        run = proposal.control_run if proposal is not None else None
        if run is None:
            return True
        if refinement is not None and refinement.replaced is not None:
            run.words = tuple(refinement if abs(refinement.replaced.stream_sample
                                               - word.observation.stream_sample) < self.fs//10
                              else word for word in run.words)
        same_epoch = (run.receive_epoch == self._receive_epoch
                      and run.peer_generation == self._peer_generation)
        intervening = (refinement is not None and refinement.observation.kind != Kind.WORD
                       and refinement.outcome not in (Registered.EXPIRED, Registered.DUPLICATE)
                       and refinement.observation.stream_sample
                       >= run.words[0].observation.stream_sample)
        if (same_epoch and not intervening
                and (run.response is None or self._current_response(run.response))
                and all(self._control_v27_qualifies(word) for word in run.words)):
            return True
        self._withdrawn, self._next = proposal, None
        self._held_v27_run.clear()
        if self.state != run.state:
            # The run no longer hands us the turn it opened (rows 26/46).
            self._requeue()
            self._data_packet = None
            self.state = run.state
        # A newer packet may already have established its own protection.
        if same_epoch and self.peer_phase is None:
            self.peer_phase, self.peer_watch = run.phase, run.watch
            self._peer_consumed, self._peer_cycle = run.consumed, run.cycle
            self.next_offer_at = run.next_offer_at
        return False

    def _control_run(self, run, response):
        words = tuple(next(r for r in reversed(self.events)
                           if r.observation.kind == Kind.WORD
                           and r.observation.stream_sample == onset
                           and r.outcome != Registered.DUPLICATE)
                      for onset in run)
        return ControlRun(words, self.peer_phase, self.peer_watch, self._peer_consumed,
                          self._peer_cycle, self.next_offer_at,
                          self._receive_epoch, self._peer_generation, self.state, response)

    def _ask_standing_run(self, now, due):
        run, first = self._held_v27_run, self._standing_ask
        if not run or run[0] != first:
            self._standing_ask = None
            return False
        # Row 46 / W05 05:24Z: a missed decision cannot turn a
        # receiver's V27 run into a new request. No stock late-decoder tape.
        if self._decision_late(now, due) or self.reply_pending_before(due, now):
            return False
        self._standing_ask = None
        support = self._control_run(run, None)
        reg = support.words[-1]
        run.clear()
        self._standing_turn(due, reg, self.last, support, first)
        return True

    def _standing_turn(self, due, reg, held, support, first):
        # Row 46 / W05 05:24Z: the V27 run establishes the
        # peer's receiver turn; an empty sender starts idle v13.
        self._held_v27_pending = self._deferred = None
        self._held_answer = self._accepted_proposal = None
        self.peer_phase = self._peer_consumed = None
        self._announced_phase = None
        self.revoke_peer_watch()
        self.ladder = self._payload_ladder
        # Rows 3/46 / WS8EOC-80 12-16 05:24Z: sender recovery must
        # walk v13/A,B down even after row 13 selected normal continuation.
        self.data_kind, self.long_level = self._payload_kind, self._payload_level
        self.index = 0
        self._heard, self._heard_at = reg.observation.word, None
        if self.sends_data and self._bytes_waiting():
            self._begin_data_turn(due, grant_word=reg.observation.word, offered_body=Proposal(
                Kind.BODY, held.stream_sample, status=0x40, state=self.state))
        else:
            self._confirm_request_loan()
            self._turn_body, self._turn_values = held, (idle_open(held),)
            self.state = State.ISS_LADDER
            self._short(due, 0)
        self._next = replace(self._next, control_run=support)
        self.link_events.append(dict(event='turn', at=reg.observation.stream_sample,
            word=reg.observation.word, responds_to=reg.responds_to, first=first))

    def _held_word_v27_run(self, reg, now):
        """WS8EOC 80 m 11-25 13:47Z keyed V27 at our key + 0.93 every cycle from
        76.609 to 119.109 while we held X27 to its v5/B, and neither side moved.
        Two such copies with no peer packet between are a run. The stock entry
        can request after a control answer; otherwise, at the hold bound the
        old ladder entry takes the turn and other entries close. WS8EOC 11-14
        02:16Z keyed the same run to our hand-back body, which is not a word."""
        obs = reg.observation
        held = self.last
        pending = self._held_v27_pending
        late, response = False, None
        if pending is not None:
            initial, answer, origin = pending.response, pending.answer, pending.origin
            same = (reg.replaced is not None
                    and abs(reg.replaced.stream_sample-initial.observation.stream_sample) < self.fs//10)
            authorized = (pending.receive_epoch == self._receive_epoch
                          and pending.peer_generation == self._peer_generation
                          and self._current_response(initial)
                          and (self._receive_active or self._receive_epoch == 0))
            if not authorized:
                self._held_v27_pending = None
                self._held_v27_run.clear()
                return False
            if same:
                if not obs.provisional:
                    self._held_v27_pending = None
                held = answer
                late = self.last is not answer
                response = initial if late else None
            else:
                origin = None
        else:
            origin = None
        if origin is None and held is not None and obs.stream_sample < held.stream_sample:
            answered = next((e for e in reversed(self._emissions.values())
                             if e.stream_sample < obs.stream_sample), None)
            if (answered is not None and (answered.kind, answered.word, answered.state)
                    == (held.kind, held.word, held.state)):
                # Read behind the key of the next copy of our word, it answers
                # the copy before and counts as if read in time: left out, a
                # link whose reads all came late never asked for the turn.
                held, late = answered, True
        if (not self._bare_word(obs) or obs.word != 'V27' or obs.weak
                or obs.unexpected or reg.outcome in (Registered.EXPIRED, Registered.DUPLICATE)
                or self.state != State.IRS_ANSWER or held is None or held.kind != Kind.WORD
                or held.state != State.IRS_ANSWER or held.word == 'Y27'
                or not self._in_answer_slot(obs.stream_sample, held, repeated=True)):
            return False
        if origin is None:
            accepted = self._held_answer
            origin = (accepted.answer if accepted is not None
                      and accepted.answer.receive_epoch == self._receive_epoch
                      and accepted.generation == self._peer_generation else held)
        if obs.provisional:
            if reg.outcome == Registered.NEW and self._current_response(reg):
                self._held_v27_pending = PendingV27(reg, held, origin, self._receive_epoch,
                                                    self._peer_generation)
            return False
        # Row 46 / K5RAV-20m 12-16 22:27Z: a qualified receiver run
        # restores our sender even behind bootstrap words after an unread
        # greeting. No stock tape covers this late-read crossing.
        stock_run = self.breakin == 'stock'
        if self.breakin == 'stock' and (reg.responds_to not in (None, held.stream_sample)
                                       or not self._control_v27_qualifies(reg)):
            return False
        run = self._held_v27_run
        if any(abs(obs.stream_sample - onset) < self.fs//10 for onset in run):
            return False
        if run and abs(obs.stream_sample - run[-1] - round(self.timing.cycle_s*self.fs)) > round(.035*self.fs):
            run.clear()
        run.append(obs.stream_sample)
        if len(run) == 2:
            self.link_events.append(dict(event='peer-v27-run', at=obs.stream_sample,
                                         first=run[0], held=held.word))
        if (len(run) >= 2 and self.breakin == 'stock' and self.sends_data and self._bytes_waiting()
                and not self.app_done and not self._closing_failure
                and (self.close_context is not None or self._request_standing(answers=True))):
            # A peer standing V27 every 1.25 s behind our request or close
            # request has granted it: with bytes queued v13/A goes 0.317-0.331 s
            # after its V27 (k0003 1462.187, 1474.961; S2 9.032). VE3KPG-40
            # 12-12 19:32Z stood V27 from 81.566 behind our close request at
            # 79.391 and we answered V27 to each. A run behind our answer words
            # alone (WS8EOC 12-05 05:38Z) grants nothing and is asked below.
            cycle = round(self.timing.cycle_s*self.fs)
            due = self._own_slot()
            due += max(0, (max(now + self.lead - self.fs//1000, obs.stream_sample) - due + cycle - 1)//cycle)*cycle
            run.clear()
            self.close_context = None
            self._held_v27_pending = self._deferred = None
            self._held_answer = self._accepted_proposal = None
            self.link_events.append(dict(event='turn', at=obs.stream_sample, word=obs.word,
                                         responds_to=reg.responds_to, first=None))
            self.ladder = self._payload_ladder
            self.index = 0
            self._begin_data_turn(due, grant_word=obs.word, offered_body=Proposal(
                Kind.BODY, held.stream_sample, status=0x40, state=self.state))
            return True
        # A standing run is asked with nothing queued too: WS8EOC 80 m 12-10
        # stood V27 to 35 of our T27s halfway through its greeting, then fell
        # silent. With the turn and no bytes we idle and hand it back.
        asks = stock_run and self.close_context is None and not self.app_done
        if self.managed_application and not self._turn_data_ready() and not asks:
            # The application's progress deadline bounds an incomplete mail
            # exchange. The V27 copy counter must not initiate an empty turn
            # (including a close request) while waiting for the greeting.
            if len(run) == 2:
                self.link_events.append(dict(event='standing-v27-blocked', at=obs.stream_sample,
                    reason=('standing V27; greeting incomplete; no eligible reply'
                            if not self.allow_breakin else 'standing V27; no eligible reply'),
                    copies=len(run), answer_at=held.stream_sample,
                    answer_origin=origin.stream_sample, accepted_target=origin.accepted_target,
                    peer_control=origin.peer_control, receive_epoch=self._receive_epoch,
                    application_deadline=self.application_deadline))
            return False
        if asks and len(run) >= 2:
            # VE3KPG 12-04: v61, v60, then standing V27 on our U27's
            # answer raster, with the greeting still incomplete. One word
            # can occur mid-ladder; two consecutive words without a packet
            # establish the same IRS posture as after a normal data ACK.
            # Our raster's first slot after this word, or after now once a
            # repeat has keyed under it.
            cycle = round(self.timing.cycle_s*self.fs)
            due = self._own_slot()
            after = now + self.lead - self.fs//1000 if late else obs.stream_sample
            due += max(0, (after - due + cycle - 1)//cycle)*cycle
            if not late and self._decision_late(now, due):
                # WS8EOC-80 12-10 09:17Z confirmed each of 17 copies about
                # 15 ms past its slot's decision: that slot keeps our word,
                # the next one asks.
                self._standing_ask = run[0]
                return False
            # A just-keyed repeat has no new source transaction to drain.
            # Its physical word still finishes before the next legal slot;
            # all other pending replies and crossing packets keep protection.
            repeated = (self.last if late and not self.last.current_slot_accepted
                        and self.last.accepted_target == held.accepted_target else None)
            if (not self._decision_late(now, due)
                    and not self.reply_pending_before(due, now, exclude_reply=repeated)):
                support = self._control_run(run, response)
                first = run[0]
                run.clear()
                self._standing_turn(due, reg, held, support, first)
                return True
        if not self.v27_run_hold or len(run) < self.v27_run_hold:
            return False
        turn = self.breakin != 'stock' and self.turn_entry == 'ladder'
        self.link_events.append(dict(event='peer-v27-run-exit', at=obs.stream_sample,
                                     copies=len(run), action='turn' if turn else 'answer'))
        run.clear()
        due = self.next_raster(now)
        if turn:
            self._run_cadence = obs.stream_sample
            self.link_events.append(dict(event='turn', at=obs.stream_sample, word=obs.word,
                                         responds_to=reg.responds_to))
            self._take_word_turn(self._turn_raster(now), obs.word)
        else:
            self._close_on_hold(due, f'no progress after {self.v27_run_hold} peer V27 copies')
        return True

    @staticmethod
    def _copy_form(obs):
        return 'sf8' if obs.sf8 else obs.form

    def _same_untaken_copy(self, obs):
        previous = self._untaken_copy
        if (previous is None or self.state != State.IRS_ANSWER
                or obs.kind not in (Kind.NORMAL, Kind.LONG)
                or obs.weak or obs.unexpected or obs.late_decode or not self._heard_copy(obs)):
            return False
        old, epoch, generation = previous
        if obs.frame is None and self._copies_taken_packet(old, obs):
            return False
        # Row 42, S2 74.960 -> 78.712: under a plain register the stock IRS
        # refuses the second unread copy on the sender's raster; a form it
        # cannot read gives it no identity to compare (K4MSU-80 12-19 02:42Z
        # drew 16 X27 and lost the link). A read copy still needs the proof.
        # Under T27 the stock IRS holds one unread copy and refuses the
        # second (S2 70.882 T, 74.632 X); VE3KPG-40 12-20 03:48Z drew our
        # T27 to every unread SL4 trial and never came down.
        unread = (obs.frame is None and self._register in ('X27', 'V27', 'T27')
                  and not (obs.kind == Kind.NORMAL and obs.header == 'A'))
        return (epoch == self._receive_epoch and generation == self._peer_generation
                and old.frame is None and self._heard_copy(old) and not old.weak and not old.unexpected
                and old.kind == obs.kind
                and (unread or obs.repeat_of == old.stream_sample
                     and self._copy_form(obs) is not None
                     and self._copy_form(old) == self._copy_form(obs))
                and abs(obs.stream_sample-old.stream_sample-round(self.timing.period(obs.kind)*self.fs))
                    <= self.fs//20)

    @staticmethod
    def _heard_copy(obs):
        """A whole field placed on the raster, or a normal long its trainings
        place at the reader's 0.45 candidate knee: its body read can land
        after the answer is due. VE3KPG-80 12-20 04:05Z keyed SL6 c3 from
        1113.916 at 0.47-0.87, never read; only those heads reached the
        decision, and we held V27 for every copy to the silence limit. A whole
        SF8 field too faint for liveness is still a copy (`SF8_COPY_KNEE`)."""
        return (obs.placed and (obs.extent_s or obs.duration_s)
                >= (3.27 if obs.kind == Kind.LONG else .8)
                or obs.kind == Kind.LONG and (obs.sf8 and obs.extent_s is not None
                    or obs.form == 'normal-long' and obs.coherence >= .45))

    def _refusal_word(self):
        """The word that refuses an unread packet. An up-trial is refused by
        the plain word opposite the one saved before our T27, and the sender
        re-cuts it lower (S2 74.632 X after V63.382 -> T67.134; VE3KPG-80
        12-18 07:11Z re-cut 20 trials so); anything else draws Z27 (row 42)."""
        trial = self._irs_trial
        if self._register == 'T27' and trial is not None and trial[0] == self._receive_epoch:
            return 'V27' if trial[2] == 'X27' else 'X27'
        return ack_word(self._register, 'refused')

    def _copies_taken_packet(self, old, obs):
        """Whether an unread packet lies on the raster of copies we read of the
        packet we took, after taking it: the sender still repeats that packet
        (rows 2/35b). Its unread copy draws the taking word again, never Z27
        (N5TRS-20 12-19 15:13Z: c1 taken with V27 at 35.696, read again on
        header B through 39.771; the unread 42.271 copy drew Z27). A normal
        on header B is a repeat even when the taking read was the only one:
        WS8EOC-40 12-19 22:39Z took c3 on B at 31.010 and refused its unread
        B copies at 34.436, and the sender walked bytes we held down to SL4.
        A long's own new header ends the repeats: VE3KPG-80 12-20 04:05Z read
        c2 twice and then keyed c3 from 1113.916, never read."""
        held = self._held_answer
        repeat = held is not None and (held.copy or obs.kind == Kind.NORMAL and obs.header == 'B')
        if (held is None or not repeat or held.kind != obs.kind
                or held.answer.receive_epoch != self._receive_epoch
                or held.generation != self._peer_generation
                or obs.header in ('A', 'new')
                or self._new_packet_at is not None and self._new_packet_at > held.onset):
            return False
        cycle = round(self.timing.period(obs.kind)*self.fs)
        offset = (obs.stream_sample-held.onset) % cycle
        return obs.stream_sample > held.onset and min(offset, cycle-offset) <= self.fs//20

    def _answer_unresolved(self, due, incoming, now, head=None):
        if (self._next is not None and self._next.current_slot_accepted
                or self._past(now, due) or self._long_owns_answer(due)):
            return
        if (self.state == State.IRS_ANSWER and head is not None
                and self.pending.get(head.stream_sample, {}).get('unread_y27')):
            # Rule 4 / w0913 493.456: unread opening repeats V27;
            # KB5LZK 12-17 20.991 keeps this Y27's short raster.
            self._blocked_redue = False
            self._next = Proposal(Kind.WORD, due, word=self._register,
                state=State.IRS_ANSWER, purpose='repeat-request',
                current_slot=head.stream_sample, current_slot_accepted=False)
            return
        # A Y27 head can repeat an established BODY answer; it cannot create
        # the first answer or turn a held NORMAL/control into a BODY context.
        if (self.state == State.IRS_ANSWER
                and (incoming is None and head is not None and head.word == 'Y27'
                     and not head.provisional and not head.weak
                     and self._held_answer is not None
                     and self._held_answer.kind == Kind.BODY
                     and not self._long_peer_open()
                     or incoming is not None and incoming.kind in DATA_KINDS
                     and (incoming.kind in (Kind.LONG, Kind.CHIRP) or not self._long_peer_open()))):
            self._blocked_redue = False
            self._next = self._held_proposal(due, incoming,
                slot=head.stream_sample if incoming is None else incoming.stream_sample)
            if incoming is not None:
                self._unread_candidate = incoming
                self._clean_long = None
                # Rows 41/42: only adjacent copies on the sender's raster can
                # request down. The first unread copy holds (S2 70.882 T);
                # long U is the mon 3958/3962 exception. Neither liveness
                # counts nor decoder diagnostics establish a refused packet.
                if (self._same_untaken_copy(incoming)
                        and self._register in ('X27', 'V27', 'T27', 'U27')
                        and not (incoming.kind == Kind.LONG and self._register == 'U27')
                        and head is None and self.close_context is None
                        and not self._read_unacknowledged()):
                    self._next = Proposal(Kind.WORD, due,
                        word=self._refusal_word(), state=State.IRS_ANSWER,
                        purpose='refuse-form', current_slot=incoming.stream_sample,
                        current_slot_accepted=False, receive_epoch=self._receive_epoch)
        elif (self.state == State.ISS_LADDER and self._opening and self.first_body
              and head is not None and head.word == 'Y27'
              and (head.extent_s is None or .50 < head.extent_s <= .85)
              # A weak word spanning a body still places one: WS8EOC 80 m
              # 12-10 17.262 (match .856, extent .799) went unanswered.
              and not head.provisional and (not head.weak or head.extent_s is not None)
              and not self._long_peer_open()):
            # WS8EOC 1107 17.242: the gateway's Y27 + body broke into our opening
            # and three unread copies drew silence. The word we hold asks for
            # it again; a 0x40 request's answer is our grant. The role stays
            # until the body is read, which decides it.
            self._blocked_redue = False
            self._opening_wait = self._train_active = False
            # The 1114 break-in interrupted the first opening short, before
            # the v38 train. A completed opening retains its existing WORD
            # receive path, including when it later repeats the first short.
            first_stage = all(e.value == self.ladder[0] for e in self._emissions.values()
                              if e.kind == Kind.SHORT)
            self._opening_unread_head = (head.stream_sample
                if first_stage and head.extent_s is None else None)
            self._opening_breakin_head = head.stream_sample if head.extent_s is None else None
            if head.extent_s is not None and .50 < head.extent_s <= .85:
                self._opening_answer_head = head.stream_sample
            self._next = Proposal(Kind.WORD, due, word=self._register, state=None,
                                  purpose='repeat-request', current_slot_accepted=False)
        elif ((self._repeating_opening_breakin() or self._owes_opening_answer())
              and incoming is not None
              and incoming.kind in (Kind.NORMAL, Kind.BODY)):
            self._blocked_redue = False
            self._next = replace(self._held_proposal(due, incoming), state=None)
        elif self._opening_hold is not None and self.state == State.ISS_LADDER:
            self._next = replace(self._opening_hold, stream_sample=due, repeat=True)

    def _cancel_deferred(self, reason):
        if self._deferred is not None:
            # WHY row 34, WS8EOC-80 12-17 14:14:47Z:
            # cancelling a take cannot leave its held receipt able to take
            # an unread changed form through _held_proposal.
            held = self._held_answer
            if (held is not None and held.onset == self._deferred[0]
                    and held.answer.kind == Kind.WORD and held.answer.word != 'Y27'):
                self._held_answer = replace(held,
                    context=dict(held.context, deferred_cancelled=True))
            self.link_events.append(dict(event='deferred-answer-cancelled',
                                         at=self._deferred[0], reason=reason))
            self._deferred = None

    def _repeat_of_deferred(self, reg, now):
        obs = reg.observation
        if (self._deferred is None or obs.provisional or obs.weak or obs.unexpected
                or reg.outcome in (Registered.DUPLICATE, Registered.EXPIRED)):
            return False
        sample, pending = self._deferred
        body = pending['body']
        if obs.stream_sample <= sample + self.fs // 10:
            return False
        repeat = (min(abs(obs.stream_sample - sample - self._answer_cycle(body)),
                      abs(self.answer_at(obs.stream_sample, body.kind)
                          - pending['due'])) <= self.fs // 10
                  and (obs.kind == body.kind or body.kind == Kind.BODY and obs.word == 'Y27'))
        if repeat and obs.frame is None and obs.kind != Kind.SHORT:
            pending.update(current_slot=obs.stream_sample, current_slot_accepted=False)
            return False
        same = (obs.frame is not None and body.frame is not None
                and (obs.frame.status.byte, obs.frame.data) == (body.frame.status.byte, body.frame.data)
                or obs.kind == body.kind == Kind.SHORT and obs.value == body.value)
        if repeat and same:
            pending.update(current_slot=obs.stream_sample, current_slot_accepted=True)
            measured = self.answer_at(obs.stream_sample, obs.kind)
            if not obs.late_decode and (
                    not self._past(now + self.lead, measured)
                    or abs(measured - pending['due']) > round(.035 * self.fs)):
                # Rows 35/35b / W05 05:24Z: a checked repeat owns its
                # measured answer instant, including short-class bodies.
                # Read after that instant, the owed slot keeps the copy's
                # raster due when it lies within the 35 ms answer tolerance.
                pending['due'] = measured
            if obs.frame is not None:
                identity = obs.frame.status.byte, obs.frame.data
                if obs.kind != Kind.LONG:
                    self._sf8_acks.pop(identity, None)
                elif obs.late_decode or self.sf8_eligible is None or self.sf8_eligible(obs):
                    self._sf8_acks[identity] = obs
            return True
        self._cancel_deferred('different packet' if repeat else f'peer {obs.kind}')
        return False

    def decide(self, now, *, peer_present=False):
        if self._slot_decision is not None:
            return self._slot_decision.proposal
        self._decide(now, peer_present=peer_present)
        self._fill_announced()
        return self._request_for_offer()

    def _fill_announced(self):
        """Bytes queued after the short was taken still ride in the empty long
        or chirp it announced."""
        p = self._next
        if (p is not None and p.purpose == 'fill' and p.state == State.ISS_DATA
                and p.kind in (Kind.LONG, Kind.CHIRP) and not p.payload
                and self.last is not None and self.last.kind == Kind.SHORT
                and not self.outbox.inflight
                and self._turn_data_ready() and not self._closing_failure):
            self._data(p.stream_sample)

    def _request_for_offer(self):
        """Whatever a slot was about to answer, a standing offer draws the
        request, never an ack word: requesters key Y27 + the 0x40 body to the
        first readable copy of an offer whatever its counter (k0003 1458.161,
        1468.437, 1477.460, 1529.911; S2 108.380, 115.560). K4MSU-80 12-10
        09:12Z acked c2 and c3 copies and the gateway kept offering 40 s.
        An idle rung draws it too (k0006 v13); a short announcing a long draws
        its word, which lets the sender go on to that long; a slot with
        nothing decoded asks only as `_asks` says.

        A station that gave up a turn having moved nothing lets the peer's
        rungs run to their packet: two that both ask on v13 trade empty turns
        for as long as each has bytes."""
        p = self._next
        # v13 following a body with source can lead straight to v60.
        after_body = (self._body_read_at is not None and self.last is not None
                      and self.last.current_slot == self._body_read_at)
        idle_rung = (p is not None and p.peer_control == 13
                     and self.sends_data and self._counter_bytes_waiting()
                     and not after_body and not self._yielded)
        if (p is not None and p.kind == Kind.WORD
                and (self._offer_unanswered is not None or idle_rung)
                and self.breakin == 'stock' and self.close_context is None
                and self.state in (State.IRS_ANSWER, State.IRS_BREAKIN)
                and p.state in (State.IRS_ANSWER, State.IRS_BREAKIN)
                and (p.current_slot_accepted and p.peer_control < 16 if p.peer_control is not None
                     else p.current_slot_accepted and p.purpose != 'repeat-request' or self._asks())):
            accepted, self._accepted_proposal = self._accepted_proposal, None
            if self._wants_turn(p.stream_sample, offered=True, invited=True):
                self._break_in(p.stream_sample, peer_raster=False)
            else:
                self._accepted_proposal = accepted
        return self._next

    def _decide(self, now, *, peer_present=False):
        if self.state == State.DOWN:
            return None
        if self._gateway_listen is not None:
            return None
        if self._turn_body is not None and self.state != State.ISS_LADDER:
            self._turn_body, self.index = None, 0
        if self._application_limits(now):
            return None
        if self._close_pending is not None and self.state not in (State.DOWN, State.IRS_CLOSE):
            if self.operator_close_requested is not None:
                taken = (self.outbox.arq.tx_acked_bytes >= self._refused_data_end
                         and self._refused_offer is None)
            else:
                taken = (not self._owes_take()
                         or now >= self._close_pending + round(CLOSE_TIMEOUT_S*self.fs))
            # Row 47: once the peer holds the turn our refused packet is
            # moot and the close is Y27 + 0x20 in its answer slot.
            if taken or self.state not in ISS_TURN:
                self._start_close(now)
        if (self._next is not None and self._next.purpose in ('peer-close', 'peer-close-prefix')
                and self._next.stream_sample < now):
            # A refused physical key still owes the close word on the
            # same short raster; crossing planning alone never rolls it.
            self._place_packet(self._next, self._slot_from(
                self._next.stream_sample, round(self.timing.cycle_s*self.fs), now))
        context = self._accepted_proposal
        if (context is not None and self._next is context[0]
                and self._past(now, self._next.stream_sample)):
            proposal, sample, pending, generation = context
            self._next = self._accepted_proposal = None
            if (not pending.get('fallback') and generation == self._peer_generation
                    and pending.get('receive_epoch') == self._receive_epoch):
                self._defer(sample, pending, self.answer_at(sample, pending['body'].kind))
        if (self._next is not None and self._next.kind == Kind.WORD
                and self._next.state in (State.IRS_ANSWER, State.IRS_BREAKIN)
                and self._past(now, self._next.stream_sample)
                and (not self._read_unacknowledged()
                     or self._next.ack_identity is None and not self._next.current_slot_accepted
                     and self.last is not None
                     and self._next.stream_sample <= self.last.stream_sample)):
            # Rule 1, WS8EOC 12-12 19:01Z: a spent receive slot cannot
            # displace the current slot's held answer with a stale proposal.
            # Rows 33/38, WS8EOC 12-12 21:11Z: an unserved read still owns
            # its answer; a future planning horizon is no physical deadline.
            # A no-credit fallback already keyed in its slot is spent even
            # with an owed receipt (WS8EOC 12-16 05:24Z, 56.290).
            self._next = None
        if self.state == State.DOWN:
            return None
        if (self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                and self._heard == 'W27'
                and self._next is not None
                and self._next.state == State.ISS_DATA
                and self._next.stream_sample < now + self.lead):
            self._place_packet(self._next, self.next_raster(now))
        if not (peer_present or self._peer_present) and self._close_expired(now):
            return None
        ctx = self.close_context
        if (ctx is not None and not ctx.resumed and self.state == State.IRS_ANSWER
                and self._close_resumes(ctx, now)):
            self._resume_close(now)
        # A current-slot decision must supersede an earlier slot's fallback.
        entries = list(self.pending.items())
        if self._deferred is not None:
            entries.insert(0, self._deferred)
        for sample, pending in entries:
            selected_repeat_answer = False
            deferred = pending.get('due')
            if sample in self._decided and deferred is None:
                continue
            incoming = pending.get("body")
            # Row 28: the checked body owns its answer despite a refined
            # head (WS8EOC 15:29Z 917292 -> 917295), never a later cycle.
            onset = (incoming.stream_sample if incoming is not None
                     and incoming.kind == Kind.BODY and pending.get('accepted') else sample)
            due = deferred or self.answer_at(onset, incoming.kind if incoming else Kind.BODY)
            if deferred:
                # The driver decides on the repeat's own onset, which may sit a
                # few milliseconds either side of the original raster.
                slack = round(self.timing.period(incoming.kind) * self.fs) // 2
                if now < due - self.lead - slack:
                    continue
                if now > due - self.lead + slack:
                    if (self.breakin == 'stock' and incoming.frame is not None
                            and incoming.frame.status.protocol == 2
                            and incoming.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                            and self.state in (State.IRS_ANSWER, State.IRS_BREAKIN)):
                        # Row 43, WS8EOC-80 77.865: a missed offer still
                        # owes our request body, not a take of an unread packet.
                        cycle = round(self.timing.period(incoming.kind)*self.fs)
                        due = self._slot_from(due, cycle, now + self.lead)
                    else:
                        self._cancel_deferred('deferred slot passed')
                        self.unread += 1
                        continue
                self._deferred = None
            elif now < due - self.lead - self.fs//1000:
                continue
            late = not deferred and self._decision_late(now, due)
            close_candidate = (ctx is not None and self.state == State.ISS_CLOSE
                               and sample in self._close_candidates)
            incoming = pending.get('body')
            empty_request = (incoming is not None and incoming.frame is not None
                             and empty_turn(incoming.frame.status, incoming.frame.data))
            if close_candidate and (incoming is None or incoming.frame is None or empty_request):
                word = pending.get('word')
                bare = (word is not None and word.word == 'Y27' and not word.provisional
                        and not word.weak and word.extent_s is not None
                        and 0 < word.extent_s <= .50 and incoming is None)
                if not (bare or empty_request) and now < sample + round(.810*self.fs):
                    return None
                self._decided.add(sample)
                self._blocked_redue = False
                if empty_request and not late and not ctx.grants:
                    # K4MSU 05:05Z 81.611: Y27 + idle 0x40 is the peer taking the
                    # turn; it keys on 1.25 s from there, so its answer is a word.
                    self._next = Proposal(Kind.WORD, due, word='V27',
                                          state=State.IRS_ANSWER, purpose='close-grant',
                                          current_slot=sample)
                elif bare and not late and not ctx.grants:
                    self._next = Proposal(Kind.BODY, due, status=0x40,
                                          state=State.IRS_ANSWER, purpose='close-grant',
                                          current_slot=sample)
                else:
                    self._dropped.add(sample)
                    self.unread += 1
                continue
            if close_candidate:
                self._close_candidates.pop(sample, None)
                if ctx.first_request == sample:
                    ctx.first_request = None
                if ctx.last_request == sample:
                    ctx.last_request = None
            self._decided.add(sample)
            if self._requesting():
                self._blocked_redue = False
            word = pending.get("word")
            bare = (
                word is not None
                and not word.provisional
                and not word.weak
                and word.extent_s is not None
                and word.extent_s <= 0.50
                and "body" not in pending
            )
            accepted = pending["accepted"]
            if accepted:
                self._opening_hold = None
            empty = (accepted and incoming is not None and incoming.kind == Kind.BODY
                     and incoming.frame.status.protocol in (0, 2)
                     and not source_payload(incoming.frame.status, incoming.frame.data))
            grant = accepted and empty_request and incoming.kind == Kind.BODY
            if (empty and ctx is not None and self.state == State.ISS_CLOSE
                    and ctx.head_at is not None and ctx.head_at > self.last.stream_sample
                    and sample >= ctx.head_at - round(.035*self.fs)
                    and (self._next is None and ctx.emission == self.last.stream_sample
                         or self._next is not None and self._next.state == State.ISS_CLOSE)):
                # Rule 8 / row 47: the closer's Y27 + 0x20 answers the
                # peer's request in its slot, each copy of it too; it is no
                # repeat of an older ask. Row 48: a peer that read our 0x20
                # answers X27, not another body.
                if self._next is None:
                    self._body(due, 0x20, State.ISS_CLOSE)
                else:
                    self._next = replace(self._next, stream_sample=due)
                continue
            if self._closing_turn(due) and not grant:
                # K4SPB 05:11Z: the gateway held its fill longs for 26 s while
                # we keyed nothing. Every slot, read or not, asks for the turn.
                if not late:
                    self._break_in(due)
                continue
            if accepted and self._past(now, due):
                if not deferred:
                    self._defer(sample, pending, due)
                continue
            if (late and not accepted) or not (bare or accepted):
                self._dropped.add(sample)
                self.unread += 1
                if self._peer_request(sample, word, incoming):
                    # Rule 1 / row 22: a late read still owes the request,
                    # never the old data's silence walk-down. No stock late-read tape.
                    cycle = round(self.timing.cycle_s*self.fs)
                    # Rule 1, k0003 1488.986 -> 1489.910: crossing
                    # the planning lead alone cannot discard a live answer.
                    if self._past(now, due):
                        due += max(0, (now+self.lead-due+cycle-1)//cycle)*cycle
                    self._answer_peer_request(due, sample)
                    continue
                if (not self._past(now, due) and self._handed_back() and incoming is None
                        and word is not None
                        and word.word == 'Y27' and not word.provisional and not word.weak
                        and self._in_answer_slot(sample, self.last)):
                    # Rows 22/26: the Y27 head in our offer's answer slot is the request
                    # for the turn, its body read or not (k0003 1488.986
                    # drew V27 at 1489.910).
                    self._next = Proposal(Kind.WORD, due, word='V27', state=State.IRS_ANSWER,
                                          purpose='peer-grant', current_slot=sample)
                    continue
                self._answer_unresolved(due, incoming, now, word)
                # k0003 1534.257: an unread grant draws the request again.
                if (not self._decision_late(now, due) and word is not None
                        and not word.provisional):
                    if (incoming is None and self._heard_counter(sample, word)
                            and not self._answer_in_slot(due, now)):
                        self._answer_heard_counter(due, sample)
                    elif (self.breakin == 'stock' and self.state == State.IRS_BREAKIN
                            and self.offers_turn() and not self._answer_in_slot(due, now)):
                        self._blocked_redue = False
                        self._body(due, 0x40, State.IRS_BREAKIN)
                        self._next = replace(self._next, retry_of=self.last.stream_sample,
                                             current_slot=sample, current_slot_accepted=False)
                    elif self._requesting():
                        self._break_in(due)
                continue
            if self._opening:
                self._opening = False
                self._opening_wait = False
                self._opening_unread_head = self._opening_breakin_head = None
                self._opening_answer_head = None
                self.ladder = self._payload_ladder
                self.index = 0
            identity = ((incoming.frame.status.byte, incoming.frame.data)
                        if incoming is not None else None)
            if (ctx is not None and ctx.grants and not ctx.resumed
                    and self.state == State.IRS_ANSWER and accepted and empty_request):
                self._resume_close(due, exact=True, reply_to=sample)
                continue
            if (ctx is not None and ctx.grants and self.state == State.IRS_ANSWER
                    and bare):
                if ctx.expired_at is not None:
                    self._resume_close(due, exact=True, reply_to=sample)
                continue
            repeat = False
            status = incoming.frame.status if accepted else None
            # A stock station asks for every offered turn, with or without
            # bytes: KY2D keyed its 0x40 body to N9VC's 0x42 long holding
            # nothing (k0003 1480.887). A normal's offer reaches the same
            # body through the grant below.
            offered = (self.breakin == 'stock' and self.sends_data and status is not None
                       and status.protocol == 2 and incoming.kind in (Kind.LONG, Kind.CHIRP))
            field = incoming.frame.data if status is not None else b''
            link_idle = accepted and not source_payload(status, field)
            # A data packet whose field ends in padding draws the request when
            # bytes wait, its repeats too: gateways granted requests keyed to
            # fill or part-filled packets without the offer bit (WS8EOC 09-29
            # 23:27Z, WS8EOC 11-28, K4MSU 12-12 02:35Z, WS8EOC 12-12 04:48Z),
            # and WS8EOC-40 12-12 14:28Z repeated a part-filled packet without
            # end while we acked it. A peer body is a turn request, answered
            # by its own rules.
            idle = (status is not None and status.protocol == 0
                    and (incoming.kind != Kind.BODY
                         and (link_idle or not status.source_mode and field[-1:] == bytes([spec.IDLE]))
                         if self.breakin == 'stock' else link_idle))
            invitation = accepted and empty_request
            if (deferred and accepted and self.breakin == 'stock' and status.protocol == 2
                    and incoming.kind != Kind.BODY and not self._offer_open(sample)
                    and self._peer_heard is not None and self._peer_heard[0] > sample
                    and not pending.get('current_slot_accepted')):
                self._next = self._held_proposal(due, incoming, slot=pending.get('current_slot'))
                continue
            if accepted:
                self._offer_unanswered = (
                    incoming.stream_sample if self.breakin == 'stock'
                    and (invitation or deferred and status.protocol == 2)
                    and incoming.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                    and self.state in (State.IRS_ANSWER, State.IRS_BREAKIN) else None)
            queued_turn = (
                self.state == State.IRS_ANSWER
                and sample != self._retake_reply_onset
                and (self.identification_closing or offered
                     or self._closing_failure and invitation
                     or (self.sends_data and self._bytes_waiting()
                         if self._long_peer_open()
                         else self.outbox.queued and self.allow_breakin))
                and self._wants_turn(due, offered=offered, invited=invitation)
                and self.close_context is None
                and not pending.get('data_reply')
                and not pending.get('peer_handover')
            )
            long_invitation = (accepted and incoming.kind in (Kind.LONG, Kind.CHIRP)
                               and status.protocol == 2 and pending.get('answer') is not None)
            counter = (accepted and (self.state == State.IRS_BREAKIN
                                     or self.state == State.ISS_DATA_ACK and pending.get('counter_reply'))
                       and (pending.get('counter_reply')
                            or invitation
                            # After our request the peer's Y27 + body is its counter
                            # whatever its status (WS8EOC-40 12-12 14:33Z 37.859,
                            # status 0x00 fill); our data goes 0.925 s after it
                            # (k0003 1460.937).
                            or self.breakin == 'stock' and link_idle and self.last is not None
                            and self.last.kind == Kind.BODY and self.last.status == 0x40)
                       and incoming.kind == Kind.BODY and self.last is not None
                       and (pending.get('responds_to') == self.last.stream_sample
                            or self.breakin == 'stock' and deferred
                            and self.last.retry_of is not None
                            and pending.get('responds_to') == self.last.retry_of)
                       and not incoming.provisional and not incoming.weak)
            last = self.last
            if (grant and self.breakin == 'stock' and last is not None
                    and (last.state == State.ISS_GRANT or last.purpose == 'peer-grant')
                    and last.ack_identity is not None
                    and empty_turn(Status.from_byte(last.ack_identity[0]), last.ack_identity[1])):
                # An unread tail can put us in IRS_YIELD before the request repeats.
                self._next = replace(last, stream_sample=due, current_slot=sample, accepted_target=None)
                repeat = True
            elif pending.get('peer_request'):
                # Row 22 permits V27 to a data-bearing request. Grant it
                # before sending bytes its synchronous host delivery queued.
                self._answer_peer_request(due, sample,
                    received_data=bool(source_payload(status, incoming.frame.data)))
            elif pending.get('offer_request'):
                # Rows 22/26: K4MSU-80 05:28Z's empty request needs V27
                # at 101.281 when no bytes wait; a 0x40 body counters it.
                if pending.get('offer_counter'):
                    self._body(due, 0x40, State.ISS_GRANT)
                else:
                    self._answer_peer_request(due, sample,
                        received_data=bool(source_payload(status, incoming.frame.data)))
            elif (sample == self._retake_reply_onset and accepted
                    and status.protocol in (0, 2)
                    and not pending.get('peer_handover')
                    and not pending.get('data_reply')):
                self._next = (replace(pending['answer'], stream_sample=due)
                              if pending.get('answer') is not None else
                              Proposal(Kind.WORD, due, word='V27',
                                       state=State.IRS_ANSWER))
            elif (self.breakin == 'stock' and grant and self.state == State.IRS_ANSWER
                  and self.close_context is None and not self._bytes_waiting()
                  and not (self._last_ack is not None and identity == self._last_ack[0]
                           and self._last_ack[1].purpose == 'peer-grant')):
                # N9VC and KY2D answer a body request with their own 0x40
                # body (k0003 1460.011, 1472.786, 1481.811); the S2 stations
                # answer it V27 (119.910). Either hands the turn over.
                # A checked repeat of a request already granted V27 instead
                # keeps that grant below, including after a no-credit register
                # repeat (K4MSU 244.980 -> 246.230 -> 247.480).
                self._body(due, 0x40, State.ISS_GRANT)
            elif (self.breakin == 'stock' and accepted and (invitation or long_invitation)
                  and self.state in (State.IRS_ANSWER, State.IRS_BREAKIN)
                  and incoming.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                  and self.close_context is None and not pending.get('data_reply')
                  and self._wants_turn(due, offered=True, invited=True)):
                # Row 43 / rule 6: an offer with data still draws our request
                # after our grant (k0003 1477.460; S2 115.560), before the
                # pending handover's ordinary taking word.
                self._invited_at = incoming.stream_sample
                self._break_in(due)
            elif pending.get('peer_handover') and accepted and pending.get('answer') is not None:
                self._next = replace(pending['answer'], stream_sample=due)
            elif pending.get('watch_recovery') and pending.get('answer') is not None:
                # A packet on the incumbent's raster is not a grant to our
                # request. A simultaneous 0x41 offer gets its counted ACK;
                # continued data/repeats keep the peer's turn and ACK chain.
                self._next = replace(pending['answer'], stream_sample=due)
            elif long_invitation:
                # Each offer draws the request, under the cooldown and after
                # one already asked: K4MSU 80 m 12-10 kept offering c1-c3
                # (277.25-299.76) under our first and every later request.
                again = (offered and self.state == State.IRS_BREAKIN
                         and self.close_context is None and self._wants_turn(due, offered=True))
                spaced = offered or self.next_offer_at is None or due >= self.next_offer_at
                if (queued_turn and spaced or again) and not pending.get('watch_recovery'):
                    self._invited_at = incoming.stream_sample
                    self._break_in(due)
                else:
                    self._next = replace(pending['answer'], stream_sample=due)
            elif queued_turn and (idle or invitation or self.identification_closing):
                if invitation:
                    self._invited_at = incoming.stream_sample
                self._break_in(due)
            elif (self.state == State.IRS_BREAKIN
                  and (idle or self.breakin == 'stock' and invitation and incoming.kind == Kind.NORMAL)
                  and self.outbox.queued and self.allow_breakin):
                if invitation:
                    self._invited_at = incoming.stream_sample
                self._break_in(due)
            elif (accepted and self.state == State.IRS_BREAKIN
                  and status.protocol != 2 and not counter
                  and self._last_ack is not None and identity == self._last_ack[0]
                  and self._last_ack[1].state == State.IRS_BREAKIN):
                # A counter's fill body repeats the last counter's byte for
                # byte; it is still a counter (WS8EOC-40 12-19 15:30Z 43.460).
                self._break_in(due)
            elif ((self.state == State.ISS_HANDBACK or self._handed_back()) and grant
                    and self.last is not None
                    and pending.get('responds_to') == self.last.stream_sample):
                # Rows 22/26: a decoded request grants the peer's short-class raster.
                self._next = Proposal(Kind.WORD, due, word='V27', state=State.IRS_ANSWER,
                                      purpose='peer-grant', current_slot=sample)
            elif pending.get('data_reply') and grant:
                self._body(due, 0x40, State.ISS_GRANT)
            elif counter:
                self._answer_counter(due, incoming)
            elif (identity is not None and self._last_ack is not None
                    and identity == self._last_ack[0]
                    and not (incoming.frame.status.protocol == 2
                             and not self._last_ack[1].payload and self.sends_data
                             and self.state in ISS_TURN and self._bytes_waiting())):
                response = self._last_ack[1]
                repeat = True
                if response.kind == Kind.WORD and pending.get('answer') is not None:
                    response = pending['answer']
                if not deferred:
                    self._log_answer('acked-repeat', sample, response, repeat=True)
                if response.kind == Kind.WORD:
                    state = (State.IRS_ANSWER if self.state == State.IRS_BREAKIN
                             and incoming.kind == Kind.NORMAL
                             and incoming.frame.status.protocol == 0 else self.state)
                    self._next = replace(response, stream_sample=due, state=state)
                    selected_repeat_answer = accepted
                elif response.payload:
                    if (self._data_packet is not None and self.outbox.inflight == response.payload
                            and self._data_packet.payload == response.payload):
                        self._retry_data(due)
                    else:
                        self._last_ack = None
                        self._body(due, 0x40, State.ISS_GRANT)
                elif self.grants >= 4 and self.ladder and not self._taking_source_offer(identity):
                    self._requeue()
                    self._short(due, 0)
                else:
                    self._next = replace(response, stream_sample=due)
            elif (accepted and incoming.frame.status.protocol == 2
                    and (incoming.kind == Kind.NORMAL and self.state == State.IRS_BREAKIN
                    and self.breakin != 'stock'
                    and not self._long_peer_open() and self.peer_watch is None or
                    grant and (
                    self.state == State.IRS_BREAKIN and (not self._long_peer_open()
                    or self.last is not None and pending.get('responds_to') == self.last.stream_sample) or
                    self.state == State.ISS_GRANT and self.last is not None
                    and self.last.state == State.ISS_GRANT
                    and pending.get('responds_to') == self.last.stream_sample))):
                self._answer_counter(due, incoming)
            elif accepted and pending.get('answer') is not None:
                self._next = replace(pending['answer'], stream_sample=due)
            elif accepted and incoming.frame.status.protocol == 1:
                # The close body draws X27 and the v37 behind it V27 (k0003
                # 1540.140, 1541.387; S1 115.150, 116.400).
                self._next = Proposal(Kind.WORD, due,
                                      word='X27',
                                      state=State.IRS_CLOSE,
                                      ack_identity=identity, current_slot=sample)
            elif bare or accepted and incoming.frame.status.protocol == 2:
                if accepted and incoming.kind == Kind.NORMAL:
                    self._invited_at = incoming.stream_sample
                self._grant(due, incoming)
            answering_current = (self._next is not None
                                 and (self._next.accepted_target in (None, sample)
                                      or selected_repeat_answer))
            if deferred:
                slot = pending.get('current_slot')
                verified = (pending.get('current_slot_accepted') and slot is not None
                    and abs(self.answer_at(slot, incoming.kind)-due) <= self.fs//10)
                # WHY rows 34/7, rule 1; WS8EOC-80 12-17
                # 14:14:47Z 472.155 -> 479.330: only a verified same repeat
                # owns a deferred take; unread slots repeat our last keyed word.
                if (answering_current and self._next.kind == Kind.WORD
                        and (self._next.word != 'Y27'
                             # Rule 3 can retain a taking Y27 after request
                             # recovery. In IRS_ANSWER it needs this slot's
                             # checked repeat just like any other taking word.
                             or self._next.state == State.IRS_ANSWER)
                        and not verified):
                    self.link_events.append(dict(event='deferred-answer-cancelled', at=sample,
                        reason='slot packet not verified as the same repeat'))
                    held = self._held_answer
                    if held is not None and held.onset == sample:
                        self._held_answer = replace(held,
                            context=dict(held.context, deferred_cancelled=True))
                    slot = slot if slot is not None else due-round(self.t[incoming.kind]*self.fs)
                    for head, context in self.pending.items():
                        body = context.get('body')
                        if (abs(head-slot) <= self.fs//10 and body is not None
                                and body.kind in (Kind.LONG, Kind.CHIRP)
                                and not context.get('accepted')):
                            self._decided.add(head)
                            self._dropped.add(head)
                    # The read opening body already established reception;
                    # hold its unread copy without restoring the sender's word clock.
                    purpose = ('slot-hold' if incoming.kind == Kind.BODY
                               and self.state == State.ISS_LADDER else 'repeat-request')
                    self._next = Proposal(Kind.WORD, due, word=self._register,
                        state=self._next.state, purpose=purpose, current_slot=slot,
                        # Drain this pre-deadline receipt's word before closing;
                        # neither the receipt nor the unread slot earns ACK credit.
                        accepted_target=sample if self.close_context is not None else None,
                        current_slot_accepted=False, receive_epoch=self._receive_epoch)
                    self._accepted_proposal = (self._next, sample, dict(pending),
                                               self._peer_generation)
                    continue
            if (answering_current and accepted and identity is not None
                    and self._next.kind == Kind.WORD):
                self._next = replace(self._next, receive_epoch=pending.get('receive_epoch'),
                                     source_root=pending.get('source_root'))
            if answering_current and identity is not None and self._next.kind != Kind.SHORT:
                self._next = replace(self._next, ack_identity=identity)
            if (answering_current and accepted and self._next.kind == Kind.WORD
                    and self._next.state == State.IRS_ANSWER):
                slot = pending.get('current_slot', due-round(self.t[incoming.kind]*self.fs))
                if (deferred and self.state == State.IRS_ANSWER
                        and not pending.get('current_slot_accepted')):
                    self._next = self._held_proposal(due, incoming, slot=slot, log=False)
                self._next = replace(self._next, accepted_target=sample, current_slot=slot,
                                     receive_epoch=pending.get('receive_epoch'),
                                     source_root=pending.get('source_root'),
                                     current_slot_accepted=pending.get('current_slot_accepted', not deferred))
                self._accepted_proposal = (self._next, sample, dict(pending),
                                           self._peer_generation)
            elif (self._next is not None and accepted and self._next.kind == Kind.BODY
                    and self._next.state == State.ISS_GRANT and self._next.status == 0x40
                    and not self._next.payload and self._next.stream_sample == due):
                self._accepted_proposal = (self._next, sample, dict(pending),
                                           self._peer_generation)
            if answering_current and identity is not None and self._next.kind != Kind.SHORT:
                self._log_answer('long-answer' if incoming.kind == Kind.LONG else 'normal-answer',
                                 sample, self._next, repeat=repeat or deferred)
        if (self._closing_turn(now) and self.peer_phase is not None
                and (self._next is None or self._next.state == State.IRS_BREAKIN)):
            # This decision's slot, even before its long decodes, and not one a
            # cycle on that an earlier request was placed at.
            self._break_in(now + self.lead - round(.035 * self.fs))
        if self._train_expired(now):
            return self._next
        if self._opening_wait and not self.pending:
            self._repeat_opening(now)
            return self._next
        handback_due = (self._handback_attempted and self._hold_until is not None
                        and self.next_raster(now) >= self._hold_until)
        if (self.state in (State.ISS_HOLD, State.ISS_GRANT, State.ISS_HANDBACK)
                and self._hold_until is not None and (now >= self._hold_until or handback_due)
                and (self._next is None or self._next.state in (
                    State.ISS_HOLD, State.ISS_GRANT, State.ISS_HANDBACK))):
            close_at = (max(now + self.lead,
                            min(self.next_raster(now), self._hold_until))
                        if handback_due else now + self.lead)
            if self.managed_application and not self.app_done:
                self._handback_exit(self.next_raster(now))
                self._hold_until = None
            else:
                self._handback_exit(close_at)
        if (self.managed_application and not self.app_done
                and self.state == State.ISS_HOLD and not self._bytes_waiting()
                and self.next_offer_at is not None and self.next_raster(now) >= self.next_offer_at
                and self._waiting_ack is None
                and (self._next is None or self._next.state == State.ISS_HOLD)):
            self._body(self.next_raster(now), 0x40, State.ISS_HANDBACK)
        if (self._next is not None or self._deferred is not None
                or any(s not in self._decided for s in self.pending)):
            return self._next
        if (self.state == State.ISS_HOLD and self._data_packet is not None
                and self._data_packet.purpose == 'fill'):
            # Rows 2/11/12, rule 4: an unanswered offer
            # owns its cut when source arrives; three copies spend its form.
            # No stock tape establishes that count.
            self._retry_data(self.next_raster(now))
        elif self._handed_back():
            # An offer nobody took is keyed again (S2 5.610, 6.840).
            # FAILDOWN / audit 4: this recovery uses the counted idle cut too.
            self._idle(self.next_raster(now), offer=True)
            self._next = replace(self._next, repeat=self.last.kind == Kind.NORMAL)
        elif (self.state == State.ISS_HOLD and self.sends_data and self._bytes_waiting()
              and self._data_ahead is not None and self._data_ahead.keyed is self.last):
            ahead, at = self._data_ahead, self.next_raster(now)
            if (self._asked_behind_ahead()
                    and now < ahead.asked_at + round(
                        (self._peer_key(Kind.BODY) + WORD_HORIZON_S + self.timing.path_s)*self.fs)):
                return None
            if ahead.expired and ahead.keyed_repeats:
                # Neither packet was answered: the one before goes again as it
                # was cut, and its own copies then lower its form.
                self._data_ahead = None
                self._data_packet, self.data_repeats = ahead.packet, ahead.repeats
                self._next = replace(ahead.packet, stream_sample=at, repeat=False)
            else:
                # An empty packet keyed on a word not yet read whole goes
                # again. Text lent before that word settles would be credited
                # to the packet before.
                self._next = replace(self.last, stream_sample=at,
                                     header=self._repeat_header(self.last), repeat=True)
                self._data_ahead = replace(ahead, proposal=self._next)
        elif self.state == State.ISS_HOLD and self.sends_data and self._bytes_waiting():
            if self._handback_attempted:
                self._begin_data_turn(self.next_raster(now), word_yield=True)
            else:
                self._data(self.next_raster(now))
        elif self.state == State.ISS_HOLD and self.sends_data:
            self._idle(self.next_raster(now), offer=self.last is not None and self.last.kind == Kind.NORMAL
                       and self.last.state == State.ISS_HOLD and bool(self.last.status & 0x40))
        return self._next

    def _log_answer(self, event, at, answer, *, repeat):
        identity = answer.ack_identity
        if answer.purpose == 'repeat-request':
            event = 'repeat-request'
        self.link_events.append(dict(event=event, at=at, kind=answer.kind,
            register=self._register, word=answer.word, reason=answer.ack_reason,
            counter=identity[0] & 3 if identity else None,
            status=identity[0] if identity else None, repeat=bool(repeat),
            accepted_target=answer.accepted_target, current_slot=answer.current_slot,
            current_slot_accepted=answer.current_slot_accepted))

    def peer_cycle(self, silent, at):
        if self.state == State.IRS_YIELD and silent >= 2:
            self.state = State.ISS_GRANT
            self._repeat(at)

    def _grant(self, due, incoming):
        if self.close_context is not None and self.close_context.grants:
            return
        if self._long_peer_open():
            due = self.breakin_due(due-self.lead)
            if self._wants_turn(due):
                self._break_in(due)
            else:
                self._recover_peer_turn(due)
            return
        # Once we hold the turn, a peer's empty protocol-2 body is its grant
        # whatever it followed; as IRS the same body can be its invitation.
        # Rows 22/28: KY2D requests N9VC's offered normal at 1459.087;
        # N9VC counters at 1460.011 and grants with V27 at 1461.861.
        if (self.breakin in ('y27', 'stock') and self.state == State.IRS_ANSWER
                and self._wants_turn()):
            self._break_in(due)
        elif (incoming is not None and incoming.kind == Kind.BODY and self.sends_data and self.state in ISS_TURN
                and empty_turn(incoming.frame.status, incoming.frame.data) and self._bytes_waiting()):
            self._begin_data_turn(due, State.ISS_DATA_ACK)
        elif self.grants >= 4 and self.ladder:
            self._requeue()
            self._short(due, 0)
        else:
            self._body(due, 0x40, State.ISS_GRANT)

    def _answer_counter(self, due, incoming):
        if due != self.answer_at(incoming.stream_sample, Kind.BODY):
            # Rows 28/30: WS8EOC 19:02Z's missed 17.535 counter answer
            # does not authorize a data body at 18.785 without a fresh counter.
            self._break_in(due, peer_raster=False)
            return
        # Rows 47–49: a pending close is not row 29's empty requester.
        # No stock tape covers this failed-application counter suffix.
        if (self.breakin == 'stock' and not self._closing_failure
                and self.last.purpose == 'counter-body' and self.last.payload
                and source_payload(incoming.frame.status, incoming.frame.data)):
            # Row 28 tapes a data body behind an empty counter, never behind a
            # data one. We take it with X27, having delivered it: our own body
            # draws the peer's without end, and V27 trades requests instead.
            self._requeue()
            self._data_packet = None
            self._recover_peer_turn()
            self._next = Proposal(Kind.WORD, due, word='X27', state=State.IRS_ANSWER,
                                  ack_identity=(incoming.frame.status.byte, incoming.frame.data),
                                  current_slot=incoming.stream_sample)
            return
        if self.breakin == 'stock' and not self._counter_bytes_waiting() and not self._closing_failure:
            # Row 29: KY2D answers N9VC's 1481.811 counter with V27
            # at 1482.737; N9VC keeps the sending turn at 1483.060.
            self._grant_counter(due, incoming)
            return
        if self.breakin == 'stock':
            # Rows 22/28: k0003 1460.011 -> 1460.937 is a counter
            # answered by a body; its take at 1461.861 grants v13 at 1462.187.
            # K4MSU-40 12-17 40.359 and WS8EOC-80 12-15 27.210 are counters.
            # The counter's Y27 precedes this body's answer independently
            # of the register heard during an earlier sending turn.
            self._heard, self._heard_at = 'Y27', None
            self._counter_body(due)
            return
        self.link_events.append(dict(event='turn', at=incoming.stream_sample, word=None,
                                     responds_to=self.last.stream_sample if self.last else None))
        self._gateway_raster = incoming.stream_sample
        self._gateway_first_data = False
        self._begin_data_turn(due, State.ISS_DATA_ACK)

    def _grant_counter(self, due, incoming=None):
        self._recover_peer_turn()
        self.next_offer_at = self._offer_unanswered = None
        self._release_counter_guard()
        grant = incoming is None or empty_turn(incoming.frame.status, incoming.frame.data)
        self._next = Proposal(Kind.WORD, due, word='V27', state=State.IRS_ANSWER,
                              purpose='peer-grant' if grant else None,
                              current_slot_accepted=incoming is not None)

    def _heard_counter(self, sample, word):
        if (self.breakin != 'stock' or self.state != State.IRS_BREAKIN
                or word is None or word.word != 'Y27' or word.weak
                or self._long_peer_open() or self.close_context is not None
                or self._closing_failure or self.last is None or self.last.kind != Kind.BODY
                or not self._in_answer_slot(sample, self.last)):
            return False
        if self._bytes_waiting():
            return self.sends_data and self.allow_breakin and self._counter_bytes_waiting()
        # Only the request answering a checked idle offer establishes
        # this crossing. A retry behind an unread normal has no such
        # receipt (WS8EOC-80 12-13 108.460).
        pending = self.pending.get(sample, {})
        offer = self.last.ack_identity
        return (self._requested_last() and self._normal_offer_standing()
                and offer is not None and empty_turn(Status.from_byte(offer[0]), offer[1])
                and (word.extent_s is None or word.extent_s > .50)
                and pending.get('counter_head') == self.last.stream_sample
                and pending.get('body') is None and not self.app_done)

    def _answer_heard_counter(self, due, sample):
        self._blocked_redue = False
        if not self._bytes_waiting():
            # Row 29: grant the counter without taking its unread field.
            # K4MSU-40 12-30 kept its normal c1 raster from the Y27 at
            # 177.122. Another request covers the next packet at +1.250.
            self._grant_counter(due)
            self._next = replace(self._next, current_slot=sample)
            return
        # Row 28: a requester holding bytes answers with them (k0003 1460.937).
        self._heard, self._heard_at = 'Y27', None
        self._counter_body(due, read=False)
        # The counter's head is the slot we answer: the body stays an
        # accepted-slot emission so its taking word (row 14's V27) is read
        # as the answer to it.
        self._next = replace(self._next, retry_of=self.last.stream_sample, current_slot=sample)

    def _counter_body(self, due, *, read=True):
        # Rows 28/43: a body sent while requesting is still IRS;
        # k0003 1460.937 waits for its taking word at 1461.861 before v13.
        self._requeue()
        self._data_packet = None
        self.counter = 0
        self._first_data = True
        # The last turn's descent does not carry over: with no ladder left the
        # granting V27 took the bytes, and VE3KPG-80 12-20 05:45Z 105.868 lost
        # `FS ++` to an empty long.
        self._fresh_forms()
        # Rows 13/33: this turn's answers count from V27, so the X27 ending a
        # T27 hold refuses the trial behind this body. Read against the last
        # turn's X27 it credited the ;PR: reply, which the gateway never had
        # (WS8EOC 12-13 19:03Z 43.459, VE3KPG 12-15 15:33Z 69.716).
        self._plain_heard, self._trial_success = 'V27', None
        # Rows 22/28: local hand-back history cannot grant this counter.
        self._handback_attempted = False
        self._data(due, State.IRS_BREAKIN, Kind.BODY)
        if self._next.state == State.IRS_BREAKIN:
            self._next = replace(self._next, purpose='counter-body')
            self._counter_raster = due-round(self.t[Kind.BODY]*self.fs)
            # An unread counter body may yet be the peer's own packet: its
            # raster keeps guarding our key until something is read.
            if read:
                self._release_counter_guard()

    def _release_counter_guard(self):
        self.revoke_peer_watch()
        self.peer_phase = self._peer_consumed = None
        self._peer_cycle = self.timing.cycle_s

    def gateway_packet_due(self, at, span):
        # Rows 13–14 / rule 1: an associated taking word owns the next
        # sender slot; the old counter's inferred raster cannot cancel it.
        if (self._data_ahead is not None or self._waiting_ack is not None
                or any(prior in (State.ISS_DATA, State.ISS_DATA_ACK)
                       for prior, _, _ in self._speculative.values())):
            return None
        anchor = self._gateway_raster
        if (anchor is None or not self._gateway_first_data
                or self.state not in (State.ISS_DATA_ACK, State.ISS_LADDER, State.ISS_CLOSE)):
            return None
        cycle = round(self.timing.period(Kind.BODY)*self.fs)
        due = anchor + cycle
        while self.answer_at(due, Kind.BODY) <= at:
            due += cycle
        return due if due < at + span else None

    def listen_for_gateway(self, due):
        self._next = None
        self._accepted_proposal = None
        self._gateway_listen = due
        self._gateway_listen_misses = 0

    def gateway_listen_finished(self, next_due):
        if self._gateway_listen is None:
            return
        self._gateway_listen_misses += 1
        if self._gateway_listen_misses >= 2:
            self._gateway_listen = self._gateway_raster = None
            self._gateway_first_data = False
        else:
            self._gateway_listen = next_due

    def sf8_source(self, proposal):
        if self._slot_decision is not None:
            return self.decision_view.sf8_source(proposal)
        # A held ACK repeated in a later slot is not bound by the SF8 copy's own deadline.
        source = self._sf8_acks.get(proposal.ack_identity) if proposal.current_slot_accepted else None
        return source if source is not None and not source.late_decode else None

    def can_key(self, proposal):
        if self._slot_decision is not None:
            staged = self._slot_decision
            # Rule 1: preparation is not another physical key admission.
            return proposal is staged.proposal and staged.view._can_key(proposal)
        return self._can_key(proposal)

    def _can_key(self, proposal):
        if (proposal.control_run is not None
                and (proposal is not self._next or not self._revalidate_control_request())):
            return False
        # One admission gate owns every answer while the crossing is live.
        # Span protection may veto a slot; it cannot authorize another grid.
        # Reuse ordinary answer placement, including its 35 ms tolerance.
        counter_answer = self.peer_watch is not None and any(
            abs(proposal.stream_sample-self.answer_at(reg.observation.stream_sample, Kind.BODY)) <= round(.035*self.fs)
            and self._counter_head(reg)
            for reg in reversed(self.events))
        # Row 28: a measured counter owns its +0.925 answer independently of
        # the old long crossing's grid (K4MSU 12-17 302.154).
        request_copy = (proposal.kind == Kind.BODY and proposal.state == State.IRS_BREAKIN
                        and proposal.status == 0x40 and not proposal.payload
                        and proposal.stream_sample == self.idle_request_slot())
        if (self.peer_watch is not None and not self._normal_offer_standing()
                and not counter_answer and not request_copy):
            raster = self.answer_raster() or (self.peer_watch.onset, self.peer_watch.cycle)
            for onset, cycle in self.answer_candidates() or (raster,):
                if cycle != round(self.timing.period(Kind.LONG)*self.fs):
                    continue
                target = replace(proposal, kind=Kind.LONG, stream_sample=onset)
                if not self._in_answer_slot(proposal.stream_sample, target, repeated=True, keyed=True):
                    return False
        if self._application_limits(proposal.stream_sample):
            return False
        if self._opening_wait and self._train_expired(proposal.stream_sample):
            return False
        if self._opening_owns_answer(proposal.stream_sample):
            return False
        if proposal is self._withdrawn:
            return False
        if self.managed_application and proposal is not self._next:
            return False
        if (self.managed_application and proposal.state == State.IRS_BREAKIN
                and not self.app_done and self.close_context is None
                and not (self._turn_data_ready() or self._invited()
                         or proposal.purpose == 'gateway-irs'
                         or self.state == State.IRS_BREAKIN and self.offers_turn())):
            # Admission can discover a drained or gated queue after preparation.
            # Retire the request and its watch before returning to receive; a
            # veto alone leaves decide() serving the same unkeyable request.
            # A request already on the air goes out again until it is answered:
            # K4MSU 40 m 12-10 17:28Z retired its repeat at 48.185 with the
            # grant on the air since 47.860, and the turn was never taken.
            self._recover_peer_turn(self.breakin_due(proposal.stream_sample-self.lead))
            return False
        # The first crossing request predates its watch generation. Keep its
        # admission and cooldown checks when recovery has retired the watch.
        if (proposal.peer_watch_generation is not None
                or proposal.state == State.IRS_BREAKIN
                and (self._long_peer_open() or self.next_offer_at is not None)):
            current = self._next
            if current is None or replace(proposal, stream_sample=current.stream_sample) != current:
                return False
            if (proposal.peer_watch_generation is not None
                    and (self.peer_watch is None
                         or proposal.peer_watch_generation != self.peer_watch.generation)):
                return False
            if (self.next_offer_at is not None and proposal.stream_sample < self.next_offer_at
                    and not self._invited()):
                return False
            if not self._wants_turn(proposal.stream_sample, offered=self._invited()):
                self._recover_peer_turn(self.breakin_due(proposal.stream_sample-self.lead))
                return False
        obs = self.sf8_source(proposal)
        return obs is None or self.sf8_eligible is None or self.sf8_eligible(obs)

    def owed(self, proposal, at):
        """The sending proposal a read rolled past the slot it was owed,
        moved back to it. The slot keys what the read left the machine
        holding: the repeat, or the packet an ACK advanced to."""
        slotted = (Kind.SHORT, Kind.BODY, Kind.NORMAL, Kind.CHIRP, Kind.LONG)
        # Rule 1 / row 2: a hold's fill owns its slot as a data packet does.
        turn = (State.ISS_LADDER, State.ISS_DATA, State.ISS_DATA_ACK, State.ISS_HOLD)
        last = self.last
        if (last is not None and last.state == State.IRS_BREAKIN
                and self._grant_word == 'V27' and self._turn_body is not None
                and self._turn_body.stream_sample == last.stream_sample
                and proposal.kind == Kind.SHORT and proposal.value == self.ladder[0]
                and proposal.state == State.ISS_LADDER and at == self._own_slot()):
            # Row 26 / K4MSU 12-10 17:28Z 40.360: the first granted
            # short owns request +1.250. No stock late-decoder tape.
            return replace(proposal, stream_sample=at)
        if not (last is not None and last.kind in slotted and last.state in turn
                and proposal.kind in slotted and proposal.state in turn):
            return None
        # Chirps and longs repeat every 3.75 s with no gap (o0802 1723.666-,
        # mon 4008.223-4015.725).
        if (proposal.kind == Kind.SHORT and proposal.repeat and self.state == State.ISS_LADDER
                and self._late_rung_exit == last.stream_sample and at == self._own_slot()):
            # The read that took the rung ended before the key notice of the
            # slot behind it: the announced form keys there, not the rung
            # again (VE3KPG-40 12-12 19:39Z: U27 to v60 at 55.366 read 20 ms
            # past the decision; v60 went five more times and no long).
            self._late_rung_exit = None
            self._leave_ladder(at)
            return self._next
        return self._place_packet(proposal, at)

    def hold_slot(self, at):
        """The word for an answer slot whose proposal could not key: the one we
        keyed last, as a station that read nothing asks again. A stock modem
        skips no slot; WS8EOC 12-09 left 26.92 s and eleven
        slots from 35.67 s empty behind refused proposals. A caller owes the
        gateway's greeting the same while our repeat word stands for it."""
        if self._unread_opening_body():
            return Proposal(Kind.WORD, at, word=self.last.word, state=self.state,
                            purpose='slot-hold')
        if self.state not in (State.IRS_ANSWER, State.IRS_BREAKIN):
            return None
        request = self._request_standing() if self.state == State.IRS_BREAKIN else None
        if request is not None:
            # Rows 28/30: X27 at WS8EOC 19:02Z 17.535 took the counter's
            # body as sender (row 13); a refused data answer asks again.
            return replace(request, stream_sample=at, purpose='slot-hold',
                           retry_of=request.stream_sample)
        if self._offer_unanswered is not None and self._asks():
            # An offer is never acked (k0003 1458.161; S2 108.380): its slot
            # holds the request.
            self._break_in(at, peer_raster=False)
            return replace(self._next, purpose='slot-hold')
        if self.state == State.IRS_ANSWER and self._read_unacknowledged():
            # Rows 33-38: a rolled slot takes only its own checked packet;
            # otherwise row 34 holds the keyed register without spending it.
            return replace(self._held_proposal(at, log=False), purpose='slot-hold')
        last = next((e for e in reversed(self._emissions.values())
                     if e.kind == Kind.WORD and e.word != 'Y27'), None)
        if last is None:
            return None
        return Proposal(Kind.WORD, at, word=last.word, state=self.state, purpose='slot-hold')

    def slot_held(self, proposal):
        if (self._read_unacknowledged()
                and proposal.accepted_target == self._held_answer.onset):
            # Rule 3: this physically keyed taking word spends the receipt.
            self._next = proposal
            self.keyed()
        self._slot_hold = proposal
        if self._next is not None and self._next.stream_sample <= proposal.stream_sample + self.fs//10:
            # K4MSU 40 m 12-10 17:28Z: the word recovery left for 48.185 was
            # served again for 49.435 after V27 held 48.185, and that slot
            # went empty behind its refusal.
            self._next = None

    def keyed(self, at=None):
        staged, self._slot_decision = self._slot_decision, None
        if staged is not None:
            # Rules 1/3 / rows 13-14: one key commits one publication's bytes
            # and notification.
            staged.commit(self)
            self._slot_keyed = staged.slot
        proposal = self._next
        if proposal is None:
            raise RuntimeError("no proposal to key")
        recut, self._form_recut = self._form_recut, None
        if (recut is not None and self._data_packet is recut[1]
                and replace(proposal, stream_sample=recut[0].stream_sample,
                            chirp_slot=recut[0].chirp_slot) == recut[0]):
            self._step_down(proposal.stream_sample, refused=recut[2])
            # Row 11/rule 4: later source cannot change a prepared cut,
            # including its offer bit or the waveform already rendered.
            self._next = proposal
        self._slot_hold = None
        if self._ladder_exit is not None:
            self._ladder_exit = (*self._ladder_exit[:2], None)
        ahead, self._data_ahead = self._data_ahead, None
        if ahead is not None and proposal is not ahead.proposal:
            if (ahead.keyed is not None and ahead.expired and proposal.repeat
                    and any(proposal.kind == packet.kind and proposal.status == packet.status
                            and proposal.payload == packet.payload
                            for packet in (ahead.packet, ahead.keyed))):
                # Rule 3, ede2a637 at 0 dB: the rollback
                # retry cannot erase the successor's loan and revive retired
                # source on a later requeue; no stock tape covers this rollback.
                self._data_ahead = ahead
            ahead = None
        origin = getattr(self, '_grant_receive_origin', None)
        if not (origin is not None and self.last is origin.actual
                and proposal.repeat and proposal.kind == self.last.kind == Kind.BODY
                and proposal.state == self.last.state == State.ISS_GRANT
                and proposal.status == self.last.status == 0x40
                and not proposal.payload and not self.last.payload
                and proposal.purpose is None and self.close_context is None):
            self._grant_receive_origin = None
        if proposal.receive_epoch is not None and proposal.receive_epoch != self._receive_epoch:
            self._next = None
            raise RuntimeError('stale receive answer')
        self.keyed_ack = {}
        self._answering = None
        self._key_irs_trial(proposal)
        candidate = self._unread_candidate
        # A refusal is answered by a re-cut, whose first copy holds again
        # (S2 74.632 X refuses the trial, 78.382 X holds the SF8 re-cut).
        if (proposal.kind == Kind.WORD and proposal.word != 'Y27'
                and proposal.purpose != 'refuse-form'
                and not proposal.current_slot_accepted and proposal.ack_identity is None
                and candidate is not None and candidate.frame is None
                and proposal.current_slot == candidate.stream_sample):
            self._untaken_copy = candidate, self._receive_epoch, self._peer_generation
        elif (proposal.ack_identity is not None or proposal.word == 'Y27'
              or proposal.purpose == 'refuse-form' or proposal.state in ISS_TURN):
            self._untaken_copy = None
        if (self._unread_candidate is not None
                and self._unread_candidate.header in ('A', 'new')):
            self._new_packet_at = self._unread_candidate.stream_sample
        self._unread_candidate = None
        if (proposal.kind != Kind.WORD or proposal.word == 'Y27'
                or sender_reaction(self._register, proposal.word) in ADVANCES):
            self._last_take = proposal.stream_sample if at is None else at
        if proposal.kind == Kind.WORD:
            self.keyed_ack = dict(
                register=self._register,
                answers_counter=proposal.ack_identity[0] & 3 if proposal.ack_identity else None)
            if proposal.word != 'Y27':
                if (proposal.word in ('X27', 'V27') and proposal.word != self._register
                        and proposal.peer_control is None and proposal.source_root is not None
                        and self._control_roots.get(proposal.responds_to) == proposal.source_root):
                    self.adapter.peer_short(None, proposal.source_root[1])
                self._register = proposal.word
                if proposal.word != 'T27':
                    self._probe_resume_register = None
        elif proposal.state in ISS_TURN:
            # Whatever we send as the sending station, the receive turn after
            # it starts from V27 (k0003 1474.961, S2 9.032: X27 to the first
            # v13 behind a grant).
            self._register = 'V27'
        proposal = replace(
            proposal, stream_sample=proposal.stream_sample if at is None else at,
            control_run=None,
            # Y27 to a repeated packet still asks, and V27 grants it
            # (K4MSU-40 11-25 15:05Z 75.350).
            state=State.IRS_BREAKIN if proposal.word == 'Y27' else proposal.state,
        )
        if proposal.purpose == 'peer-grant':
            self._yielded = self._bytes_waiting() and not self._turn_moved
            self._peer_grant_request = None
        if proposal.state == State.IRS_BREAKIN:
            if (self.app_done and self.breakin == 'stock' and self._bytes_waiting()
                    and self.peer_phase is not None and self.peer_phase.kind == Kind.SHORT):
                self._interrupted_peer = True
            # Our request ends the wait on a turn we granted: its counter is
            # row 28's, not the handover's (VE3KPG-40 12-19 05:03Z answered
            # five counters X27 or V27 after the gateway's idle turn).
            self._awaiting_peer_turn = False
        if (self._gateway_raster is not None and proposal.state == State.ISS_DATA_ACK
                and proposal.payload):
            self._gateway_first_data = True
        train_root = self.train_root_for(proposal)
        if train_root is not None:
            self._train_keyed[proposal.stream_sample] = train_root
        if train_root is not None and train_root == proposal.stream_sample:
            self._train_root = train_root
            self._train_active = False
            self._train_fallback = False
            self._train_fallback_keyed = False
            self._train_elapsed = 0
            self._train_heads.clear()
            self._train_wall_end = self._wall_clock() + 9*self.timing.cycle_s
            if proposal.kind == Kind.SHORT and proposal.value == 38:
                self._opening_end = min(
                    train_root + round(10*self.timing.cycle_s*self.fs),
                    self.session_end or train_root + round(10*self.timing.cycle_s*self.fs))
                self._opening_wall_end = self._wall_clock() + 10*self.timing.cycle_s
        elif (train_root is not None and self._train_active
              and proposal.stream_sample >= train_root + round(8*self.timing.cycle_s*self.fs)):
            self._train_fallback_keyed = True
        self._next = None
        waiting_emission = (proposal.state == State.ISS_HOLD and not proposal.payload
                            and proposal.kind == Kind.NORMAL)
        counter_request = proposal.purpose in ('counter-body', 'counter-request')
        phase = self.peer_phase
        unresolved = (counter_request or not proposal.payload
                      and proposal.state in (State.ISS_GRANT, State.IRS_BREAKIN)
                      and phase is not None
                      # Only the stock grammar's request is watched: its retries
                      # are bare words, which leave the peer's raster audible.
                      and (self._long_peer_open()
                           or proposal.state == State.IRS_BREAKIN and self.breakin == 'stock')
                      and abs((gap := proposal.stream_sample - self.answer_at(phase.onset, phase.kind))
                              - round(gap/phase.cycle)*phase.cycle) <= round(.035*self.fs))
        if unresolved and self.peer_watch is None and not counter_request:
            # A BODY can repeat every 3.75 s while the next peer packet can start at +1.25.
            self.peer_watch = PeerWatch(phase.onset, round(self.timing.period(phase.kind)*self.fs),
                next((r.observation.cfo_hz for r in reversed(self.events)
                      if r.observation.stream_sample == phase.onset), 0.),
                next(_peer_watch_generations), 0, None)
        if unresolved and self.peer_watch is not None:
            renewing = self.next_offer_at is not None and proposal.stream_sample >= self.next_offer_at
            self.peer_watch = replace(self.peer_watch, attempts=1 if renewing else self.peer_watch.attempts+1,
                                      last_attempt=proposal.stream_sample)
            if renewing:
                self.next_offer_at = None
        elif (not unresolved and (proposal.payload or proposal.state in ISS_TURN
              or proposal.state in (State.ISS_CLOSE, State.IRS_CLOSE))):
            self.revoke_peer_watch()
        if (self.peer_watch is not None
                and self.peer_watch.cycle == round(self.timing.period(Kind.LONG)*self.fs)
                and proposal.kind == Kind.WORD and proposal.state == State.IRS_ANSWER
                and proposal.current_slot_accepted and any(
                    self._counter_head(reg)
                    and abs(proposal.stream_sample-self.answer_at(reg.observation.stream_sample, Kind.BODY)) <= round(.035*self.fs)
                    for reg in reversed(self.events))):
            # Row 28/34: taking the counter ends the long crossing. Its old
            # prediction cannot veto the next unread body's standing word.
            self.revoke_peer_watch()
            self.peer_phase = self._peer_consumed = self._announced_phase = None
            self._peer_cycle = self.timing.cycle_s
        acquisition = ((proposal.state in ISS_TURN and not waiting_emission)
                       or proposal.state == State.IRS_BREAKIN)
        if acquisition:
            self._retake_reply_onset = None
        if self.peer_phase is not None and proposal.kind in (Kind.WORD, Kind.BODY):
            if proposal.state in (State.IRS_ANSWER, State.IRS_BREAKIN, State.IRS_CLOSE):
                self._peer_consumed = proposal.stream_sample
        if (proposal.state in ISS_TURN and not waiting_emission and not unresolved
                or proposal.state in (State.ISS_CLOSE, State.IRS_CLOSE)):
            self.peer_phase = None
            self._peer_consumed = None
            self._peer_generation += 1
        if proposal.state in (State.ISS_CLOSE, State.IRS_CLOSE):
            self._close_receive_epoch('keyed close')
            if proposal.state == State.ISS_CLOSE and self.close_context is not None:
                self.close_context.long_cycle = self._long_close_cycle()
                self.close_context.emission = proposal.stream_sample
                self.close_context.generation = self._peer_generation
                self.close_context.first_request = None
                self.close_context.last_request = None
                self._close_candidates.clear()
        elif (proposal.purpose == 'close-grant'
              or proposal.purpose == 'peer-grant' and not self._receive_active):
            # Rows 22/26/33 / W00 00:48Z: V27 grants reception of the
            # new PM body; it is not a taking word for that unseen source.
            self._open_receive_epoch(proposal.stream_sample)
        elif acquisition and not unresolved:
            # Rule 7: ownership changes leave unresolved peer
            # bytes owed exactly once (WS8EOC-80 12-11 06:02Z; ledger gate).
            self._close_receive_epoch('local acquisition', preserve_source=True,
                                      requesting=proposal.state == State.IRS_BREAKIN)
            self._receive_boundary = proposal.stream_sample
            if (proposal.kind == Kind.BODY and proposal.state in
                    (State.ISS_GRANT, State.ISS_HANDBACK) and not proposal.payload):
                self._handoff_ticket = proposal.stream_sample
                self._granted = proposal.ack_identity
        elif waiting_emission and self._requesting_epoch == self._receive_epoch:
            # An idle packet is our turn too: the peer's next one counts afresh.
            self.adapter.end_epoch(self._receive_epoch, 'local acquisition', preserve_source=True)
            self._requesting_epoch = None
        if proposal.current_slot_accepted:
            self._cancel_deferred('our key')
        self._accepted_proposal = None
        if proposal.kind == Kind.SHORT:
            self._announcement = proposal if announced(proposal.value) is not None else None
        elif proposal.kind in DATA_KINDS and proposal.kind != Kind.BODY:
            self._announcement = None
        prior = self.state
        if proposal.state == State.ISS_CLOSE and proposal.kind == Kind.BODY:
            # An odd-counter data ACK is V27 too; a refused word-yield
            # turn or its exhausted ladder establishes the held seed.
            self._close_held_v27 = (self._peer_word == 'V27' and self._word_yield
                                    and (bool(self._data_refusals) or prior == State.ISS_LADDER
                                         or self.close_context is not None
                                         and self.close_context.held_word_yield is not None))
        if proposal.state:
            self.state = proposal.state
        if proposal.purpose == 'close-grant' and self.close_context is not None:
            self.close_context.grants += 1
            self.close_context.grant_at = proposal.stream_sample
            self._close_refusals = 0
        if self.state == State.ISS_HANDBACK:
            self._handback_attempted = True
            self.first_body = True
            if prior != State.ISS_HANDBACK:
                if self._offer_at is None:
                    self.counter = proposal.status & 3
                self._first_data = True
                self._word_yield = True
                self._handback_refusals.clear()
                self.link_events.append(dict(event='handback-offer', at=proposal.stream_sample,
                                             reason='peer IRS seed', prior=prior))
            if not proposal.repeat or self._offer_at is None:
                self._offer_at = proposal.stream_sample
                # Policy: the four-cycle hand-back hold keeps the 0.9.0
                # onair-1001-2104 replay; rows 34/46 specify receiver repeats.
                self._hold_until = proposal.stream_sample + round(4*self.timing.cycle_s*self.fs)
                self.next_offer_at = proposal.stream_sample + round(HANDBACK_REOFFER_SECONDS*self.fs)
        elif self.state not in (State.ISS_HOLD, State.ISS_GRANT) and self._turn_body is None:
            self._clear_offer()
        if proposal.payload or self.state == State.IRS_ANSWER:
            self._hold_until = None
        opening_probe = (proposal.kind == Kind.SHORT and self.state == State.ISS_LADDER
                         and self._opening_prefix is None)
        if (not opening_probe and proposal.purpose != 'repeat-request'
                and (self.state != State.IRS_ANSWER or proposal.payload)):
            self._clear_opening_credit()
        elif (self._opening_prefix is not None and proposal.kind == Kind.WORD
              and proposal.peer_control is not None):
            # Rows 4/14: every long announcement retains byte-zero credit;
            # K4MSU 12-12 04:44Z descends from v49 to v48 before its c2 long.
            self._opening_negotiated = (proposal.peer_control >> 2 in (12, 14, 15)
                                        and proposal.responds_to is not None)
        self.index = (
            proposal.index
            if proposal.kind == Kind.SHORT and proposal.value != 37
            else self.index
        )
        answered_short = (self.last is not None and self.last.kind == Kind.SHORT
                          and self.last.stream_sample == self._ladder_answered)
        self.repeats = self.repeats + 1 if proposal.repeat and not answered_short else 0
        self.last = proposal
        if (self.operator_close_requested is not None and self.operator_close_keyed is None
                and proposal.state == State.ISS_CLOSE and self._opens_close(proposal)):
            self.operator_close_keyed = proposal.stream_sample
        if proposal.kind in DATA_KINDS:
            # Row 7 repeats still owe service; policy counts no attempts
            # beyond the per-form budget, including the same-T27 path.
            self.repeats = min(self.repeats, self.retry_budget()[1] - 1)
        self._emissions[proposal.stream_sample] = proposal
        if proposal.kind == Kind.BODY and proposal.payload:
            self._body_cut = len(proposal.payload)
        if (proposal.kind == Kind.WORD and proposal.word == 'U27'
                and proposal.peer_control is not None and proposal.peer_control >= 48
                and (proposal.current_slot is not None
                     and proposal.current_slot == proposal.responds_to
                     or proposal.responds_to is not None and self._read_unacknowledged())
                and (self._announced_phase is None
                     or self._announced_phase.identity[2] != proposal.peer_control
                     or self._announced_phase.generation != self._peer_generation)):
            # Row 4/rule 1: U27 reserves the announced form's onset;
            # stock repeat answers stay 3.750 s apart (12-12 gateways).
            chirp = 52 <= proposal.peer_control < 56
            short = (proposal.current_slot if proposal.current_slot is not None
                     else proposal.responds_to)
            onset = short + round((self.timing.cycle_s + (.006 if chirp else 0))*self.fs)
            self._announced_phase = PeerPhase(onset, Kind.CHIRP if chirp else Kind.LONG,
                round(self.timing.period(Kind.LONG)*self.fs), self._peer_generation,
                (Kind.SHORT, short, proposal.peer_control))
        self._emission_epoch[proposal.stream_sample] = (
            self._receive_epoch + 1 if self._handoff_ticket == proposal.stream_sample
            else self._receive_epoch)
        if (proposal.kind == Kind.WORD and proposal.receive_epoch == self._receive_epoch
                and self._receipt is not None):
            # Rows 4/14: the announced long retains this BODY's credit across
            # repeats and unread copies (K4MSU 12-12 04:44Z uses v48).
            if (proposal.peer_control is not None and proposal.peer_control >> 2 in (12, 14, 15)
                    and proposal.source_root is not None):
                self._body_long_receipt = self._receipt
            if (self._negotiation == 0 and proposal.ack_identity == self._receipt.identity
                    and proposal.source_root == self._receipt.root
                    and proposal.word not in (None, 'Z27', 'Y27')):
                self._negotiation = 1
            elif (proposal.peer_control == 49 and self._negotiation == 1
                    and self._control_roots.get(proposal.responds_to) == proposal.source_root
                    and proposal.source_root is not None
                    and proposal.word not in (None, 'Z27', 'Y27')):
                self._negotiation = 2
                self._v49_root = proposal.source_root
            elif (proposal.peer_control == 53 and self._negotiation == 2
                    and self._control_roots.get(proposal.responds_to) == proposal.source_root
                    and proposal.source_root is not None
                    and proposal.source_root != self._v49_root
                    and proposal.word not in (None, 'Z27', 'Y27')):
                self.adapter.arm(self._receipt)
                self._negotiation = 3
        if (proposal.kind == Kind.WORD and proposal.ack_identity is not None
                and proposal.purpose != 'repeat-request'):
            self._acked_data = True
        if (proposal.kind == Kind.WORD and proposal.purpose != 'repeat-request'
                and self._read_unacknowledged()
                and (proposal.accepted_target == self._held_answer.onset
                     or proposal.ack_identity is not None
                     and proposal.ack_identity == self._held_answer.answer.ack_identity)
                and proposal.receive_epoch == self._receive_epoch):
            # Rule 3 / row 43: a keyed Y27 also takes its checked packet;
            # recovery must not issue a second taking word for that read.
            self._held_answer = replace(self._held_answer, acknowledged=True)
        if (proposal.ack_identity is not None
                and (self._last_ack is None or proposal.ack_identity != self._last_ack[0]
                     or proposal.current_slot_accepted)):
            self.acked_counter = proposal.ack_identity[0] & 3
            self._last_ack = proposal.ack_identity, proposal
            if proposal.kind == Kind.WORD:
                self._last_body_ack = proposal.ack_identity, proposal.word
                if source_payload(Status.from_byte(proposal.ack_identity[0]), proposal.ack_identity[1]):
                    self._handback_attempted = False
        self._blocked_redue = False
        self._rollback_until = None
        self._refused_due = self._resume_at = None
        if proposal.kind in DATA_KINDS and (proposal.payload or proposal.purpose == 'fill'):
            if (not proposal.repeat or self._data_episode is None
                    or not self._data_episode.matches(proposal)):
                self._retire_data_episode()
                if self._word_yield and proposal.kind != Kind.CHIRP:
                    self._data_episode_serial += 1
                    self._data_episode = DataEpisode(
                        self._data_episode_serial, proposal.stream_sample,
                        proposal.kind, proposal.status, bytes(proposal.payload))
            self.data_repeats = (
                min(self.data_repeats + 1, self.retry_budget()[1] - 1)
                if self._data_packet is not None else 0
            )
            if not proposal.repeat or self._data_packet is None:
                self._data_packet = proposal
                self._data_refusals.clear()
            if proposal.kind == Kind.CHIRP:
                self._last_chirp = proposal.status, proposal.payload
            self.breakins = 0
            if ahead is not None:
                # The packet before it is still the one unacknowledged.
                # FAILDOWN / audit 5: the successor spends its own copies;
                # its predecessor's unresolved loan spends none of them.
                same_form = (ahead.keyed is not None and proposal.repeat
                    and (proposal.kind, proposal.level, proposal.status, proposal.payload)
                    == (ahead.keyed.kind, ahead.keyed.level, ahead.keyed.status, ahead.keyed.payload))
                self._data_ahead = replace(ahead, keyed=proposal,
                    keyed_repeats=ahead.keyed_repeats + 1 if same_form else 0,
                    lowered=ahead.lowered or (ahead.keyed is not None and not same_form
                        and bool(ahead.keyed.payload)),
                    refusals=ahead.refusals if same_form else frozenset())
                self._data_packet, self.data_repeats = ahead.packet, ahead.repeats
            elif ((proposal.kind == Kind.CHIRP or self._held_data())
                  and self.data_repeats == self.retry_budget()[1] - 1):
                self._hold_exhausted_data(proposal.stream_sample)
        else:
            # A ladder/grant/receive key is not an identical data retry. Close
            # evidence was already transferred to its bounded CloseContext.
            self.exhausted_hold = None
            self._retire_data_episode()
            if ahead is not None and (proposal.kind == Kind.SHORT
                                      or proposal.state == State.ISS_HOLD and not proposal.payload):
                # Row 17's untaped announce policy cannot settle its normal
                # short's loan until the provisional T27 is confirmed, nor
                # can 925bf5aee's empty successor settle the first body's.
                self._data_ahead = replace(
                    ahead, keyed=proposal,
                    keyed_repeats=ahead.keyed_repeats + 1 if proposal.repeat else 0)
        if proposal.kind == Kind.SHORT and proposal.index == 0:
            self.grants = 0
        if self.state == State.ISS_GRANT:
            self.grants += 1
            self.unread = 0
        if self.state == State.IRS_BREAKIN:
            self.breakins += 1
        if proposal.kind == Kind.WORD and proposal.current_slot_accepted:
            if (self.close_context is not None and prior == State.ISS_CLOSE
                    and proposal.state == State.IRS_ANSWER):
                self.close_context.receive_at = proposal.stream_sample
            self.first_body = False
            if (self._handback_attempted and proposal.ack_identity is not None
                    and proposal.word == 'V27'
                    and empty_turn(Status.from_byte(proposal.ack_identity[0]), proposal.ack_identity[1])):
                self.first_body = True
        if proposal.state == State.IRS_CLOSE:
            self._peer_close_reply = None
        if staged is not None:
            for reg, completed in staged.observations[staged.accepted:]:
                self.observe(reg, now=completed)
        if proposal.purpose == 'peer-close':
            self.peer_close_keyed = proposal.stream_sample
            self.link_events.append(dict(event='peer-close-keyed', at=proposal.stream_sample,
                                         responds_to=proposal.responds_to, word=proposal.word))
        return proposal

    def _place_packet(self, packet, at):
        moved = replace(packet, stream_sample=at,
                        chirp_slot=self._chirp_slot(at) if packet.kind == Kind.CHIRP else 0)
        if self._data_ahead is not None and self._data_ahead.proposal is packet:
            self._data_ahead = replace(self._data_ahead, proposal=moved)
        if self._accepted_proposal is not None and self._accepted_proposal[0] is packet:
            self._accepted_proposal = (moved, *self._accepted_proposal[1:])
        self._next = moved
        return moved

    def _long_close_cycle(self):
        if self.last is None or self._heard != 'U27':
            return False
        if self.last.state != State.ISS_CLOSE:
            return (self.last.kind in (Kind.LONG, Kind.CHIRP)
                    and self._taken_at != self.last.stream_sample)
        if self.close_context.long_cycle and self.last.kind == Kind.BODY:
            for reg in reversed(self.events):
                obs = reg.observation
                if obs.stream_sample <= self.last.stream_sample:
                    break
                if (obs.kind == Kind.WORD and not obs.provisional and not obs.weak
                        and not obs.unexpected and reg.outcome != Registered.EXPIRED):
                    return obs.word == 'U27' and self._in_answer_slot(
                        obs.stream_sample, replace(self.last, kind=Kind.LONG))
        return False

    def wait_for_long_close(self, packet):
        # The body can draw X27 at +.925 and v37 follows at +1.250.
        # Until taken, K4MSU 08:11Z kept the preceding long's U27.
        if (self.close_context is None or not self.close_context.long_cycle
                or self.last is None or self.last.state != State.ISS_CLOSE
                or self.last.kind != Kind.BODY or packet is None
                or packet.state != State.ISS_CLOSE or packet.kind != Kind.BODY
                or self.decision_view._close_taken or self.close_context.head_at is not None
                or self.decision_view._peer_word_at > self.last.stream_sample):
            return False
        due = self.last.stream_sample + round(self.timing.period(Kind.LONG)*self.fs)
        if packet.stream_sample >= due:
            return False
        self.cancel_slot()
        self._next = None
        self._resume_at = due
        return True

    def listen_for_repeat(self, packet):
        # Three copies leave time to hear the fourth U27 before K4MSU's
        # fifth missed answer. A listen spends neither a copy nor a loan.
        if (self.breakin != 'stock' or not self.owns_data_slot() or self.last is None
                or self.last.kind not in (Kind.LONG, Kind.CHIRP)
                or self._heard != 'U27' or self.last.final or not self.last.payload
                or self.data_repeats < 2 or self._data_ahead is not None
                or packet is None or not packet.repeat or packet.kind != self.last.kind
                or self._waiting_ack is not None or self.peer_watch is not None):
            return False
        self.cancel_slot()
        self._next = None
        self._resume_at = packet.stream_sample + round(self.timing.period(packet.kind)*self.fs)
        return True

    def follow_repeat(self, obs):
        # Timing alone. A word in the listening interval answers no key.
        if (obs is None or obs.provisional or obs.weak or obs.unexpected
                or obs.word != self._heard or obs.word not in p4words.STEPS
                or not self._bare_word(obs) or not self._on_peer_carrier(obs)):
            return None
        repeat = obs.stream_sample + round(self.timing.period(Kind.LONG)*self.fs)
        self._resume_at = repeat + round(self.timing.after_their_word(Kind.LONG)*self.fs)
        return repeat

    def _retry_floor(self, packet, floor):
        # K4MSU 08:11Z held U27 for the announced long even though no
        # carrier followed it. An unkeyed short cannot end a long cycle.
        if packet is not None and (packet.state in ISS_TURN or packet.state == State.ISS_CLOSE):
            if self.last is not None and self.last.kind in (Kind.CHIRP, Kind.LONG):
                return self._own_slot(max(floor, packet.stream_sample + 1))
            if (packet.kind in (Kind.CHIRP, Kind.LONG)
                    or packet.state == State.ISS_CLOSE and (self._long_peer_open()
                        or self.close_context is not None and self.close_context.long_cycle
                        and not self._close_taken)):
                cycle = round(self.timing.period(Kind.LONG)*self.fs)
                return self._slot_from(packet.stream_sample+cycle, cycle, floor)
        return floor

    def missed_slot(self, at, floor, *, proposal=None):
        if proposal is None and self._next is not None and self._next.stream_sample == at:
            proposal = self._next
        floor = self._retry_floor(proposal, floor)
        # A canceled publication may leave a different live proposal behind.
        # Neither it nor a fallback rebuilt from last may reuse this slot.
        self._refused_due = max(self._refused_due or 0, at + 1, floor)
        if self._deferred is not None:
            sample, pending = self._deferred
            if pending['due'] < self._refused_due:
                # The receipt survives, but verification belongs to one copy.
                cycle = self._answer_cycle(pending['body'])
                later = self._slot_from(pending['due'], cycle, self._refused_due)
                self._deferred = sample, dict(pending, due=later, current_slot=None,
                                              current_slot_accepted=False)
        p = self._next
        if p is None or p.stream_sample >= self._refused_due:
            return
        if p.state == State.IRS_BREAKIN:
            due = self.breakin_due(self._refused_due - self.lead)
        elif p.kind == Kind.WORD:
            return
        elif p.state in ISS_TURN and self.last is not None and self.peer_watch is None:
            due = self._own_slot()
        else:
            cycle = (self.peer_watch.cycle if self.peer_watch is not None
                     else round(self.timing.period(p.kind) * self.fs))
            due = self._slot_from(p.stream_sample, cycle, self._refused_due)
        self._place_packet(p, due)
        # A fresh measurement of the peer can refine a request a few
        # samples earlier. Only an ISS key fixes our own phase.
        if p.state in ISS_TURN:
            self._refused_due = due

    def refused(self, reason, now=None):
        if self._next is None:
            return
        at = self._next.stream_sample
        packet = self._next
        floor = (now or 0) + self.lead
        if self._next.purpose == 'peer-grant':
            # Rows 22/26: refusal leaves this request's grant owed.
            self._peer_grant_request = self._next.current_slot
        if self._data_ahead is not None:
            # The unacknowledged packet takes the next slot in its place.
            self._data_ahead = self._next = None
            self.missed_slot(at, floor, proposal=packet)
            return
        if self._ladder_exit is not None:
            self._restore_ladder()
            self.missed_slot(at, floor, proposal=packet)
            return
        if (self._train_active and self._train_fallback
                and self._next.stream_sample == self._train_root + round(8*self.timing.cycle_s*self.fs)):
            self._next = None
            return
        self.weak_ack = None
        context, self._accepted_proposal = self._accepted_proposal, None
        if (reason == 'deadline' and context is not None and context[0] is self._next
                and context[3] == self._peer_generation
                and context[2].get('receive_epoch') == self._receive_epoch):
            _, sample, pending, _ = context
            if (pending.get('fallback') and self.state == State.ISS_LADDER
                    and self._next.state == State.IRS_ANSWER and self.last is not None
                    and self.last.kind == Kind.WORD and self.last.purpose == 'repeat-request'):
                # The answer to the opening body never aired, so on air our
                # repeat word still stands, and it is all we may key until a
                # packet reads: K4MSU 80 m 12-10 03:43Z read the greeting late,
                # lost its answer's slot and keyed nothing for 64 s.
                self._opening_hold = self.last
            self._next = None
            if not pending.get('fallback'):
                self._defer(sample, pending, self.answer_at(sample, pending['body'].kind))
            return
        if self._next.purpose == 'close-grant':
            self._next = None
            return
        if self._next.state == State.IRS_BREAKIN:
            self._blocked_redue = False
        elif self._next.kind == Kind.WORD:
            self._next = None
        self.missed_slot(at, floor)

    def _hold_exhausted_data(self, at):
        # Floor bound, rows 7/34: thirty copies retain
        # bytes, counter, word and cadence while the peer keys. No stock
        # exhaustion count; link loss belongs to the driver's no-decode gate.
        if self.exhausted_hold is None:
            self.exhausted_hold = ExhaustedHold(self._data_packet, self._heard, at)
            self.link_events.append(dict(event='exhausted-hold', at=at,
                                         word=self._heard, counter=self.counter,
                                         status=self._data_packet.status,
                                         payload=self._data_packet.payload.hex(),
                                         budget=self.retry_budget()[1]))

    def _exhaust_data(self, at):
        if (self._heard == 'Z27' and self.state == State.ISS_HOLD and not self.app_done
                and self.sends_data and self.ladder and not self._bytes_waiting()
                and self._data_packet.purpose == 'fill' and not self._data_packet.payload):
            # An empty normal refused three times goes back to the idle short
            # at its counter: VE3KPG-80 12-24 06:18Z kept Z27 over 33 of them.
            packet, self._data_packet, self.data_repeats = self._data_packet, None, 0
            self.exhausted_hold = None
            self._turn_body = packet
            self._turn_values, self.index = (12 + (2 - packet.status) % 4,), 0
            self.state = State.ISS_LADDER
            self._short(at, 0)
            return
        # Row 23 has no stock exhaustion tape: an empty fill keeps its
        # held raster until the driver's silence policy ends the link.
        if not self.app_done or self.peer_recent(at) or self._data_packet.purpose == 'fill':
            # Standing rule: exhaustion retains bytes; only a completed
            # application can select close here. Link loss is the cycle gate.
            if self.data_repeats >= self.retry_budget()[1] - 1:
                self._hold_exhausted_data(at)
            # Row 2 / rule 3: exhaustion does not restore a short's A header.
            self._next = replace(self._data_packet, stream_sample=at, repeat=True,
                                 header=self._repeat_header(self._data_packet),
                                 chirp_slot=self._chirp_slot(at),
                                 retry_of=self.last.stream_sample if self.last else None)
            return
        self._train_initial_data = False
        queued, inflight = bytes(self.outbox.arq._outbuf), self.outbox.inflight
        first_close = self.close_context is None
        self.reason = "retry budget exhausted"
        self._clear_ack_wait()
        self._speculative.clear()
        self._cancel_deferred(self.reason)
        self.pending.clear()
        self._rollback_until = None
        self._blocked_redue = False
        self._requeue()
        self._data_packet = None
        self.data_repeats = 0
        self._body(at, 0x20, State.ISS_CLOSE)
        if first_close:
            self.close_context.queued = queued
            self.close_context.inflight = inflight

    def _retry_data(self, at):
        ahead = self._data_ahead
        if (ahead is not None and ahead.expired and ahead.keyed is not None
                and ahead.keyed.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)):
            # Rows 2/7: the keyed successor goes again in its form while
            # both unconfirmed loans are retained. Z27 lowers it as it does
            # any long, whichever copies it answers (S2 78.712 -> 82.470);
            # K4MSU-40 12-20 04:02Z answered eleven copies of SL4 c3 Z27.
            packet = ahead.keyed
            due = 2 if ahead.refused or ahead.lowered else 1
            if len(ahead.refusals) >= due and packet.kind == Kind.LONG and packet.payload:
                self._next = self._cut_below(packet, at)
            else:
                self._next = replace(packet, stream_sample=at, repeat=True,
                    header=self._repeat_header(packet), chirp_slot=self._chirp_slot(at))
            self._data_ahead = replace(ahead, proposal=self._next)
            return
        if self.data_repeats >= self.retry_budget()[1] - 1:
            if self._held_data() or not self._step_down(at, defer=True):
                self._exhaust_data(at)
        else:
            self._next = replace(self._data_packet, stream_sample=at, repeat=True,
                                 header=self._repeat_header(self._data_packet),
                                 chirp_slot=self._chirp_slot(at),
                                 retry_of=self.last.stream_sample if self.last else None)

    def _held_data(self):
        packet = self._data_packet
        return packet.kind in (Kind.NORMAL, Kind.LONG) and bool(packet.payload)

    def _taking_source_offer(self, identity):
        if self.breakin != 'stock' or identity is None:
            return False
        status = Status.from_byte(identity[0])
        return status.protocol == 2 and bool(source_payload(status, identity[1]))

    def retry_budget(self):
        """(repeats of the last keying, the budget they run against)."""
        ahead = self._data_ahead
        if (ahead is not None and ahead.expired and ahead.keyed is not None
                and ahead.keyed.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                and self.state in (State.ISS_DATA, State.ISS_DATA_ACK, State.ISS_HOLD)):
            # FAILDOWN / audit 5: report the keyed successor's form,
            # not the still-unsettled predecessor's retry count.
            keyed = ahead.keyed
            budget = (DATA_COPIES if keyed.kind == Kind.CHIRP
                      or keyed.kind == Kind.LONG and keyed.payload else SHORT_COPIES)
            return min(ahead.keyed_repeats, budget - 1), budget
        # Policy: k0078b V27 x30 and D chirps x12 bound stock patience;
        # neither establishes an exhaustion count. Unlimited requests extend
        # row 30's mon pair and k0003's three; four-cycle grants/hand-backs
        # retain the onair-1001-2104 legacy hold.
        # A grant taking text can mask every repeat of the offer. Silence
        # cannot start a new ladder and cause those bytes to be requeued.
        standing = (self.state == State.IRS_BREAKIN and self.breakin == 'stock'
                    or self.state == State.ISS_GRANT and self._taking_source_offer(self.last.ack_identity))
        budget = (float('inf') if standing else
                  4 if self.state in (State.IRS_BREAKIN, State.ISS_GRANT, State.ISS_HANDBACK) else
                  8 if self.state == State.ISS_CLOSE else
                  SHORT_COPIES if self._data_packet is not None
                  and self._data_packet.kind in (Kind.BODY, Kind.LONG, Kind.NORMAL)
                  and (self.state == State.ISS_LADDER or not self._held_data())
                  else DATA_COPIES if self._data_packet is not None
                  and self._data_packet.kind in DATA_KINDS
                  else 12 if self.timing.period(self.last.kind) == self.timing.period(Kind.LONG) else 30)
        repeats = (
            self.data_repeats
            if self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
            or self._data_packet is not None and self._data_packet.purpose == 'fill'
            else self.repeats
        )
        return repeats, budget

    def _repeat(self, now=None, *, heard=None, silent=False, answered=None):
        if self.peer_watch is not None and self.state in (State.ISS_GRANT, State.IRS_BREAKIN):
            at = self.next_raster(now if now is not None else self.last.stream_sample)
            if (self.breakin != 'stock' and self.peer_watch.attempts >= 4
                    or not self._wants_turn(at, offered=self._idle_long_request())):
                self._recover_peer_turn(at)
            else:
                self._break_in(at)
            return
        if not self.last or self.last.kind == Kind.WORD:
            return
        if (self.state == State.ISS_CLOSE and self._close_alternates
                and self.last.kind == Kind.BODY and self.last.state == State.ISS_CLOSE):
            self._body(self._own_slot() if now is None else self.next_raster(now),
                       0x20, State.ISS_CLOSE)
            self._next = replace(self._next, repeat=True)
            return
        if self._v37_exhausted():
            # An on-time v37 repeat ends an unanswered close as `silence` does.
            self.link_down("close silence")
            return
        at = self._own_slot() if now is None else self.next_raster(now)
        if (self._data_ahead is not None and self._data_ahead.expired
                and self._data_ahead.keyed is not None
                and self._data_ahead.keyed.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)):
            # Row 7 / rule 3, flutter cells: silence cannot descend the
            # predecessor while its keyed successor owns the two loans.
            # No stock tape covers this recovery.
            self._retry_data(at)
            return
        normal = (self.state in (State.ISS_DATA, State.ISS_DATA_ACK) and self._data_packet is not None
                  and self._data_packet.kind == Kind.NORMAL and self._data_packet.payload)
        # The slot can come before the whole read of the word it repeats on.
        answered_normal = normal and (heard is not None or any(
            r.observation.kind == Kind.WORD and r.observation.provisional
            and r.observation.word in ('X27', 'V27', 'W27')
            and r.responds_to == self.last.stream_sample for r in reversed(self.events)))
        if answered_normal and heard != 'T27' and self.data_repeats >= SHORT_COPIES - 1:
            self._step_down(at, defer=True)
            return
        if self.exhausted_hold is not None and not answered_normal:
            self._exhaust_data(at)
            return
        if (heard == 'T27' and self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                and self._data_packet is not None
                and (self._data_packet.payload or self._data_packet.purpose != 'fill')):
            # Rows 2/7, S2 67.460-71.210: held T27 keys a long again in its
            # form, and the plain word after it settles the trial (rule 3).
            # A short-class packet held under T27 for a second copy goes
            # down behind v8 and its announcer (KB2PCN-8 12-19 14:50Z,
            # VE3KPG-40 15:39Z answered v59/B).
            packet = self._data_packet
            if (answered is not None and answered != packet.stream_sample
                    and packet.kind != Kind.LONG and self._step_down(at, defer=True)):
                return
            self._next = replace(packet, stream_sample=at, repeat=True,
                header=self._repeat_header(packet),
                chirp_slot=self._chirp_slot(at) if packet.kind == Kind.CHIRP else 0)
            return
        if (self.state == State.ISS_HOLD and self.last.kind == Kind.NORMAL
                and self.last.state == State.ISS_HOLD):
            # The three-copy cap includes empty offers (row 23 has no
            # stock exhaustion count), preserving their cut and queued source.
            if self._data_packet is not None and self._data_packet.purpose == 'fill':
                self._retry_data(at)
                return
            # Rule 1 / row 2, S2 5.610/6.840; audit 4: recovery of
            # an old empty normal registers its next counted copy as fill.
            self._next = replace(self.last, stream_sample=at, header='B', repeat=True,
                                 purpose='fill' if self.breakin == 'stock' else self.last.purpose)
            return
        if self._walk_down(at, heard):
            return
        if (silent and self._callee_body and self._first_data
                and self._data_packet is not None and self._data_packet.kind == Kind.BODY):
            # A called station's opening body goes again in every slot until the
            # caller answers it: K4MSU 11-28 16:53Z was still keying it in the
            # twelfth, WS8EOC 11-07 15:29Z and KB5LZK 12-19 00:39Z in the
            # seventh. The caller repeats v38 over any shorts keyed there, and
            # listens again only behind a Y27 head.
            self._next = replace(self._data_packet, stream_sample=at, repeat=True,
                                 retry_of=self.last.stream_sample)
            return
        if (silent and not self.data_repeats
                and self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                and self._shorts_follow('V27')):
            # A first body with nothing heard is followed by v13/A in the next
            # slot, its bytes going again in the packet the ladder announces;
            # the peer's V27 there is the same register (o0802 1716.160-1717.410,
            # k0003 1524.911-1527.411). No tape shows a sender after a copy
            # of its first body.
            # Rows 1/6/10/33, rule 3: VE3KPG 12-17 14:46:09Z and
            # 15:39:29Z's fallback cannot erase the BODY's answer identity
            # or replace its pre-fallback word history with synthetic V27.
            self._unread_body = UnreadBody(self._data_packet, self.state,
                self._heard_before(), tuple(word for word in ('X27', 'V27', 'T27', 'W27')
                    if self._advances(word) and not self._shorts_follow(word)))
            self._resend_after_ladder('V27')
            self.index = 0
            self.state = State.ISS_LADDER
            self._short(at, 0)
            return
        if (self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                and self._data_packet is not None
                and (self._data_packet.kind in (Kind.BODY, Kind.NORMAL, Kind.LONG)
                     or self._data_packet.kind == Kind.CHIRP and self._data_packet.purpose == 'fill')):
            self._retry_data(at)
            return
        repeats, budget = self.retry_budget()
        if repeats >= budget - 1:
            if (self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                    and self._data_packet is not None
                    and self._data_packet.kind in DATA_KINDS):
                # Row 2 / rule 3, K4MSU-40 12-16 15:07Z: the same V27
                # owes the same normal B; the budget only enters normal exhaustion.
                self._exhaust_data(at)
                return
            elif not self.app_done and (self.idling() or (
                    self.state == State.ISS_LADDER and self.last.kind == Kind.SHORT
                    and not self._opening and not self._bytes_waiting())):
                # Nobody has taken the short in 30 copies; the offer follows.
                self._turn_body, self.index = None, 0
                self.counter = short_counter(self.last.value)
                self._first_data = self._word_yield = False
                self.state, self._hold_until = State.ISS_HOLD, None
                self._offering = self.breakin == 'stock'
                self._idle(at, offer=True)
                return
            elif self.state == State.ISS_LADDER and self._turn_body is not None:
                self._handback_exit(at)
                return
            elif (self.state == State.ISS_LADDER
                  and (self._word_yield or self.data_kind == Kind.LONG and not self._opening)):
                # Standing rule: rows 3/46 retain the outstanding rung;
                # a retry count cannot authorize a close on a live peer.
                pass
            elif self.state == State.ISS_HANDBACK:
                self._handback_exit(at)
                return
            elif (self.state in (State.ISS_DATA_ACK, State.ISS_GRANT) and self.ladder
                  and (self.data_kind != Kind.LONG or not self._ladder_returned)):
                if self.data_kind == Kind.LONG:
                    self._ladder_returned = True
                    self._restart_packet = self._data_packet
                self._requeue()
                self._data_packet = None
                self.data_repeats = 0
                self._short(at, 0)
                return
            elif self.state == State.ISS_GRANT and not self.ladder:
                origin = getattr(self, '_grant_receive_origin', None)
                if not (origin is not None and self.last is origin.actual
                        and origin.turn_generation == self._peer_generation
                        and origin.receive_epoch == self._receive_epoch
                        and self.close_context is None and not self.app_done
                        and not self._closing_failure):
                    self._handback_exit(at)
                return
            elif (self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                  and self._data_packet is not None
                  and self._data_packet.kind in DATA_KINDS):
                self._exhaust_data(at)
                return
            elif self.state == State.ISS_GRANT:
                return
            elif self.state == State.ISS_CLOSE:
                # K4MSU-40 12-13 15:12Z still keyed after our 40.993 s
                # retry disconnect; its activity does not extend hand-back.
                # v37 repeats commit on time, so a held close spends the
                # budget here rather than in `silence`.
                self.link_down("close refused" if self.state == State.ISS_CLOSE and self._close_refusals
                               else "retry budget exhausted")
                return
        if (self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                and self._data_packet is not None and self._data_packet.kind == Kind.CHIRP):
            # Row 7: repeat the unacknowledged chirp, even when a provisional
            # row 6 advance keyed another one before the whole read disagreed.
            self._next = replace(self._data_packet, stream_sample=at, repeat=True,
                                 chirp_slot=self._chirp_slot(at))
            return
        # A gateway still in its call phase has read none of our shorts. Stock
        # leaves it on v6/A (KF7RSF 10-01); there is no packet for B to repeat.
        held = self._opening and self.call_held and 6 in self.ladder
        if held:
            self.index = self.ladder.index(6)
        self._next = replace(
            self.last,
            value=self.ladder[self.index] if self._opening else self.last.value,
            index=self.index if self._opening else self.last.index,
            stream_sample=at,
            header=(
                "A" if held else self._repeat_header(self.last)
            ),
            repeat=True,
            chirp_slot=self._chirp_slot(at) if self.last.kind == Kind.CHIRP else 0,
        )

    def silence(self, at, *, answer_due=None, peer_present=False):
        if self._slot_decision is not None:
            return
        self._silence(at, answer_due=answer_due, peer_present=peer_present)
        self._request_for_offer()

    def owns_data_slot(self):
        """Receive search mode cannot transfer an established sending turn.

        ISSWAIT / VE3KPG-40 12-18: naked unread packet observations carry
        neither a take nor a request. Qualified role transitions run before
        this test and retire the sending state and its outstanding cut.
        """
        return (self.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                and self.last is not None
                and (self._data_packet is not None or self._next is not None
                     and self._next.state in (State.ISS_DATA, State.ISS_DATA_ACK)
                     and self._next.kind in (Kind.BODY, Kind.NORMAL, Kind.LONG, Kind.CHIRP))
                and all(s in self._decided or self._naked_unread(p)
                        for s, p in self.pending.items()))

    @staticmethod
    def _naked_unread(pending):
        # A decoded word, request or accepted body owns its own answer
        # slot; only packet audio with nothing read leaves the sender's.
        incoming = pending.get('body')
        return (incoming is not None and incoming.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                and incoming.frame is None and pending.get('word') is None
                and not pending.get('accepted'))

    def _silence(self, at, *, answer_due=None, peer_present=False):
        if self.state == State.DOWN:
            return
        if self.state in (State.IRS_CLOSE, State.ISS_CLOSE):
            self._cancel_data_advance()
        if self.state == State.IRS_CLOSE and self._peer_close_reply is not None:
            if self._next is None:
                due = answer_due if answer_due is not None else self.next_raster(at)
                if not self._long_owns_answer(due):
                    self._next = replace(self._peer_close_reply, stream_sample=due)
            return
        if self._gateway_listen is not None or peer_present and self.state == State.ISS_CLOSE:
            return
        if self._ladder_exit is not None and self._next is None:
            self._restore_ladder()
        if self._next is None and (self._data_ahead is None or self._data_ahead.keyed is None):
            self._data_ahead = None
        if self._application_limits(at):
            return
        if self._close_expired(at):
            return
        if (self._opening_hold is not None and self.state == State.ISS_LADDER
                and self._next is None and not self._deferred
                and all(s in self._decided for s in self.pending)):
            due = answer_due if answer_due is not None else self.next_raster(at)
            self._next = replace(self._opening_hold, stream_sample=due, repeat=True)
            return
        if self._train_expired(at) or self._train_active:
            return
        if self._opening_wait:
            self._repeat_opening(at)
            return
        ctx = self.close_context
        if ctx is not None and self.state == State.ISS_CLOSE and ctx.first_request is not None:
            lease_end = ctx.emission + round((self.timing.theirs(Kind.SHORT) + 2*self.timing.cycle_s + .810)*self.fs)
            if at < min(ctx.end, lease_end):
                return
        if (ctx is not None and self.state == State.IRS_ANSWER and not ctx.resumed
                and (ctx.grant_at is not None or ctx.receive_at is not None)):
            if not self._close_resumes(ctx, at):
                return
            self._resume_close(at)
            return
        if (self.weak_ack is not None and self.last is not None
                and self.last.stream_sample > self.weak_ack and self._waiting_ack is None):
            self.weak_ack = None
        expired = None
        if self.state in (State.IRS_CLOSE, State.ISS_CLOSE, State.DOWN):
            self._clear_ack_wait()
        elif self._waiting_ack is not None:
            if at < self._waiting_until:
                ahead = self._data_ahead
                if ahead is not None and ahead.keyed is not None and ahead.keyed.kind == Kind.CHIRP:
                    # Rows 6/7, rule 1: the keyed advance's answer is unread;
                    # it repeats in its slot while the earlier read is pending.
                    due = self.next_raster(at)
                    self._next = replace(ahead.keyed, stream_sample=due, repeat=True,
                                         chirp_slot=self._chirp_slot(due))
                    self._data_ahead = replace(ahead, proposal=self._next)
                    return
                self._deferred_ack = self._waiting_ack
                if self._deferred_slot is None:
                    self._deferred_slot = self.next_raster(at)
                return
            expired = self._waiting_observation
            self.observe(RegisteredObservation(expired, Registered.EXPIRED, expired), now=at)
            self._expired_acks.add(expired.stream_sample)
        if self._blocked_redue:
            # A Y27 head to our data whose own body never reads blocks the
            # data states only for that body's window; the data then repeats.
            if (self.state not in (State.IRS_ANSWER, State.ISS_DATA, State.ISS_DATA_ACK)
                    or self.pending and
                    self.answer_at(max(self.pending), Kind.BODY)
                    >= at + self.lead - self.fs//10):
                return
            self._blocked_redue = False
        if self._deferred or self._next is not None:
            return
        if self.state == State.IRS_CLOSE and not self._closing_failure:
            due = answer_due if answer_due is not None else at + self.lead
            if self._long_owns_answer(due) or any(
                    s not in self._decided and p.get('accepted') for s, p in self.pending.items()):
                return
            cycles = 3 if self.last is not None and self.last.word == "X27" else 2
            if self.last is None or due >= self.last.stream_sample + cycles * round(self._peer_cycle * self.fs):
                self.link_down("peer closed")
            return
        if not self.owns_data_slot() and any(s not in self._decided for s in self.pending):
            return
        if (self.breakin == 'stock' and self._breaking_in() and self.offers_turn()
                and answer_due == self._own_slot()
                and (not self._long_peer_open() or self._invited()
                     and self.answer_at(self.peer_phase.onset, self.peer_phase.kind)
                     <= self.last.stream_sample)
                and not self.reply_pending_before(answer_due, at, exclude_reply=self.last)):
            self._break_in(answer_due, peer_raster=False)
            return
        if self.peer_watch is not None and self.state in (State.ISS_GRANT, State.IRS_BREAKIN):
            self._repeat(at)
            return
        if self.state == State.IRS_CLOSE:
            self._break_in(self.next_raster(at))
        elif self.state == State.ISS_CLOSE and self.last:
            # Row 49: an operator or application close keys v37 only after
            # the word that takes its body; until then the body goes again
            # (rule 3). 2028, VE3KPG-80 12-18 05:42Z and VE3KPG-40 12-19
            # 22:46Z each held their word through a v37 keyed without it.
            needs_take = (getattr(self, '_operator_end', False)
                          or self.app_done and not self._closing_failure
                          and not self.identification_closing)
            if (self._close_taken and self._opens_close(self.last)
                    or self.last.kind == Kind.BODY and not needs_take):
                self._next = Proposal(
                    Kind.SHORT,
                    self._own_slot(),
                    value=37,
                    state=State.ISS_CLOSE,
                )
            elif self.last.kind == Kind.BODY and getattr(self, '_operator_end', False):
                self._body(self.next_raster(at), 0x20, State.ISS_CLOSE)
            elif self._close_refusals:
                if self.repeats >= 7:
                    self.link_down("close refused")
                else:
                    self._repeat(at)
            elif self.repeats < (7 if self._close_in_peer_turn and self.last.kind == Kind.BODY else 2):
                # A peer sending in its own turn keys over our closes. K4MSU-80
                # 12-24 05:56Z sent v45 over three, to 281.504, then held V27
                # from 283.353; WS8EOC-80 12-18 18:07Z took the fifth.
                self._repeat(at)
            else:
                self.link_down("close silence")
        elif self._breaking_in():
            self._break_in(self.next_raster(at))
        elif (self.state == State.IRS_ANSWER or self._unread_opening_breakin()
              or self._owes_opening_answer()):
            due = answer_due if answer_due is not None else self.next_raster(at)
            if self._long_owns_answer(due):
                return
            if self._standing_ask is not None and self._ask_standing_run(at, due):
                return
            if (self.breakin != 'stock' and self.next_offer_at is not None
                    and due >= self.next_offer_at and self.managed_application
                    and not self.app_done and self._turn_data_ready() and self._peer_data_complete()):
                self._break_in(due)
            else:
                self._next = self._held_proposal(due)
                if self._unread_opening_breakin() or self._owes_opening_answer():
                    self._next = replace(self._next, state=None)
        elif self._repeating_opening_breakin():
            due = answer_due if answer_due is not None else self.next_raster(at)
            if self._long_owns_answer(due):
                return
            self._next = replace(self.last, repeat=True, stream_sample=due)
        elif self.state not in (State.ISS_HOLD, State.IRS_YIELD, State.DOWN):
            self._repeat(at, silent=expired is None)
        if expired is not None and self._next is not None:
            while self._next.stream_sample < at + self.lead:
                due = self._next.stream_sample + round(self.timing.period(self._next.kind) * self.fs)
                self._next = replace(
                    self._next,
                    stream_sample=due,
                    chirp_slot=self._chirp_slot(due) if self._next.kind == Kind.CHIRP else 0,
                )

    def link_down(self, reason):
        arq = getattr(self.outbox, 'arq', None)
        if arq is not None:
            contact_ended(arq, reason)
        self._grant_receive_origin = None
        self._ladder_exit = self._data_ahead = None
        self._offer_unanswered = None
        self.revoke_peer_watch()
        self._clear_offer()
        self._clear_held_word_yield()
        self._retire_data_episode()
        self._train_active = False
        self._train_initial_data = False
        self._train_heads.clear()
        try:
            self._close_receive_epoch(reason, terminal=True)
        except P4LateFrame:
            # Keep held source and the completed-callback journal for diagnosis;
            # shutdown is not permission to publish bytes after admission.
            self.adapter.failure = self.adapter.failure or "P4 source delivery incomplete at link end"
            self.link_events.append(dict(event="source-release-deferred", reason=reason))
        self._cancel_deferred('link down')
        self._opening_hold = None
        self._clear_opening_credit()
        self.weak_ack = None
        self._clear_ack_wait()
        self._requeue()
        if self._request_loan is not None:
            self.outbox.requeue_all()
            self._request_loan = None
        self.reason = reason
        self.state = State.DOWN
        self.peer_phase = None
        self._peer_consumed = None
        self._peer_generation += 1
        self._next = None
