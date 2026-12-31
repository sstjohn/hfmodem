# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""P4 session receiver: one physical-emission registry and a role-aware raster."""

from dataclasses import InitVar, dataclass, field, replace
from contextlib import contextmanager
from enum import StrEnum
from functools import lru_cache
from hashlib import blake2b
from time import monotonic, thread_time
import numpy as np
from . import p4oracle, p4words, p4robusttx, p4rx, p4shorttx, p4chirprx, p4short, p4chirp, p4robustrx, p4sf8rx, p4long, p4longtx
from . import p4combine, p4frame, p4shortlevels, p4longdecode, p4longrates, p4prepare, p4track
from . import p4robustlongtx
from .p4observation import (Kind, Observation, PEER_WORD_CFO_HZ, Registered, RegisteredObservation,
                            LONG_RESPONSE_LATE_S, P4Timing, REQUEST_RESPONSE_LATE_S,
                            WORD_HORIZON_S)

WORD_SLACK_S = .035
SCAN_WINDOW_S = 1.25
SCAN_STEP_S = .400
SCAN_ALLOWANCE_S = .080
SCAN_WAIT_HALVES_S = 1.5
EMISSION_LOOKBACK_S = 10*P4Timing().cycle_s + WORD_SLACK_S
# A peer that has sent no PACTOR-4 word or packet is keyed at for this many cycles.
UNANSWERED_CYCLES = 16
# A peer we have read may still hold its side while a fade lasts, so the link is
# kept as long as MAXError allows: 30-255, default 70, 255 for no limit (SCS
# PTC-IIIusb manual 6.56). The count is kept in short cycles, a long being
# three: 71 shorts or 24 longs, 90 s. A receiver on tape keys V27 30 times with
# nothing read (k0078b 1606.288-1642.538).
MAX_ERROR = 70
MAX_ERROR_OFF = 255
# The peer may still key every cycle, in a form we cannot read (K4MSU-80 12-19 02:42Z).
NO_DECODE_REASON = 'no decode from the peer'
# Rows 34/42: a stock receiver repeats its word to a silent sender (k0078b
# V27 x30, nothing keyed) and refuses a copy it hears but cannot read. Over a
# long's full support noise despreads to 0.067-0.095 (seg-0049, seg-0078,
# 800 windows); K4MSU-80 12-19 04:46Z's unread c2 copies read 0.10-0.30.
LONG_PRESENCE_KNEE = .12
# The same for an SF8 field whose despread symbols reach its end: white noise
# places at 0.129-0.140 (20 windows) and SF16 fields at 0.148-0.258
# (late-long recording C), while VE3KPG-40 12-20 03:48Z's unread SL4 trial
# copies placed at 0.27-0.49, their fades failing the whole-field presence rank.
SF8_PRESENCE_KNEE = .30
LONG_HEADER_LEAD = .15
SF8_COPY_KNEE = .20
"""A whole SF8 field this faint is a copy the sender keyed, not a live link.
K4MSU-80 12-19 04:52Z keyed one SL4 packet at 0.20-0.41 from 448.304 on."""
LONG_HEADER_MARGIN = .2
"""A normal long's level header over the next best match. Of 90 recorded copies
the true header led by .23 or more; heads without one led by .07 or less."""
SWEEP_OFFSETS_S = (0., -.015, .015, -.030, .030)


def _normal_form(width):
    # S1 88.680 identifies the 84-byte, width-2 short as SL6; row 17's
    # probe must distinguish it from the 40-byte SL5 form.
    level = '9/10' if width == 4 else p4shortlevels.LEVELS[width]
    return f'normal-short/SL{level}'


@lru_cache(maxsize=1)
def _warm_long():
    for sl in range(2, 11):
        # Rule 1 / cache gate: preparation must never construct
        # a higher permutation during a link; no stock negotiation tape.
        if sl >= 6 and not p4longrates.available(sl):
            continue
        if sl >= 5:
            p4longrates.level_members(np.ones(p4longrates.SYMBOLS, complex), 1., (sl,))
        # A sent field, so that the search also makes its codeword check.
        g = p4longdecode.geometry(sl)
        fields = 1.-2*p4longdecode.codeword(p4frame.Frame(
            bytes(g.data_bytes), p4frame.Status.from_byte(0), 0), g)
        p4longdecode.LongSearch([p4longdecode.LongMember(g, fields)], iterations=0).advance()
    p4track._looks()


class Role(StrEnum):
    ISS = "iss"
    IRS = "irs"


class Expect(StrEnum):
    WORD = "word"
    PACKET = "packet"


@dataclass(frozen=True)
class PreparationFailure:
    reason: str
    generation: int
    support_begin: int
    support_end: int
    input_hash: bytes
    coherence: float = 0.


@dataclass(frozen=True)
class Emission:
    kind: Kind
    role: Role
    stream_sample: int
    duration_s: float
    packet_reply: bool = False
    train: bool = False
    train_root: int | None = None
    train_words: frozenset[str] | None = None
    accepted_target: int | None = None
    current_slot: int | None = None
    current_slot_accepted: bool = True
    offers_turn: bool = False
    close_grant: InitVar[bool] = False
    word: str | None = None

    def __post_init__(self, close_grant):
        object.__setattr__(self, '_close_grant', close_grant)


@dataclass
class Clock:
    expects: Expect
    next_due: int
    after_s: float
    cycle_s: float
    cfo_hz: float
    misses: int = 0
    slack_s: float = 0.035


@dataclass(frozen=True)
class GrantEmissionContext:
    """Physical pre-key facts, never receive/source/credit permission."""
    emission: Emission
    registry: list
    generation: int
    predecessor: Emission | None
    predecessor_generation: int
    packet_due: int | None
    short_packet: bool
    peer_onset: int | None
    heads: tuple[int, ...]


@dataclass
class PeerPacketWatch:
    generation: int
    onset: int
    clock: Clock
    attempts: int
    last_attempt: int | None
    acquired_raster: tuple[int, int] | None = None
    answer_raster: tuple[int, int] | None = None
    # Onset of the burst held long on hearing alone; `verdicts` keeps each
    # heard onset's one reading.
    heard_on: int | None = None
    reference: tuple[float, float] | None = None
    verdicts: dict = field(default_factory=dict)
    answer_candidates: tuple[tuple[int, int], ...] = ()
    located_raster: tuple[int, int] | None = None
    # A long its header placed: energy heard inside it is that long's own.
    long_head: int | None = None
    burst: bool = False
    passive: bool = False


def _decoded_short(obs):
    """A word, or a robust short with its header and value, read whole."""
    if obs.provisional or obs.weak or obs.unexpected:
        return False
    if obs.kind == Kind.WORD:
        return obs.word is not None
    return (obs.kind == Kind.SHORT and obs.placed and obs.header in ('A', 'B')
            and obs.value is not None)


def _band_power(audio, fs, n=None):
    """Mean 600-2400 Hz power of each whole `n`-sample block (30 ms unless given):
    the band every packet kind occupies."""
    n = n or round(.030*fs)
    blocks = np.asarray(audio[:len(audio)//n*n], float).reshape(-1, n)
    lo, hi = round(600*n/fs), round(2400*n/fs)
    return (np.abs(np.fft.rfft(blocks, axis=1)[:, lo:hi+1])**2).sum(axis=1)/n**2


@dataclass
class CloseLease:
    emission: int
    first: int
    expiry: int
    first_request: int | None = None


@dataclass
class TrainLease:
    generation: int
    root: int
    active: int
    first: int
    expiry: int
    kind: Kind
    words: frozenset[str]
    max_slot: int = 0


class P4Receiver:
    def __init__(self, fs=48000, *, admitted=False, cfo_hz=None, chirp=False, breakin=False,
                 scan='legacy', stock_requests=True, response_late_s=WORD_SLACK_S, timing=P4Timing()):
        self.timing = timing
        if scan not in ('legacy', 'incremental'):
            raise ValueError('unknown P4 receive scan mode')
        self.scan = scan
        self.fs = fs
        self.admitted = admitted
        self.cfo_hz = cfo_hz
        self.chirp = chirp
        self.breakin = breakin
        self.stock_requests = stock_requests
        self.response_late_s = response_late_s
        _warm_long()
        self.new_call()

    def enter_link(self, cycle_s, calling):
        """Keep the opening observations when the call hands over to P4."""
        if (self.timing.cycle_s, self.timing.calling) != (cycle_s, calling):
            self.timing = P4Timing(cycle_s, calling)
            if self.hold is not None:
                self.hold.timing = self.timing
        return self.timing

    def new_call(self):
        self._signal_preparation = p4prepare.Preparation()
        self.grant_emission_context = None
        self._body_carrier_known = False
        self._word_cfo_hz = None
        self.expected = False
        self.clock = None
        self.peer_watch = None
        self._watch_read_generation = None
        self._peer_watch_evidence = {}
        self.last_emission = None
        self._announced_short = None
        self._early_short = None
        self._close_grant_word = False
        self.observations = []
        self.registrations = []
        self.consumed = None
        self.pending_body = None
        self._answered = {}
        self._body_attempted = set()
        self._chirp_decode_s = 0.
        self._chirp_shed = False
        self._read_by = None
        self._read_answered = False
        self._missed_due = None
        self.emissions = []
        self._emission_revision = 0
        self._had_irs_emission = False
        self._responds_to = {}
        self.expected_words = None
        self.hold = None
        self._body_heads = {}
        self._body_carrier_check = False
        self.live_onsets = []
        self.decoded_onsets = []
        self.peer_onset = None
        self._granted_request = None
        self.turnarounds = {}
        self._tau_seen = set()
        self.live_events = []
        self._uncached_long_levels = set()
        self._peer_heads = []
        self.max_error = MAX_ERROR
        self.peer_read = False
        self.restart_silence()
        self.completed_cycles = 0
        self._counted_cycle = None
        self._counted_live_onset = -1
        self.capture_gaps = []
        self.acked_counter = None
        self.normal_deadline = None
        self.probes_pending = False
        self.probe_costs = []
        self.sf8_deadline = None
        self.long_deadline = None
        self._long_jobs = {}
        self._remembered_longs = {}
        self._long_copies = {}
        self._long_frontend_s = {}
        self._long_head_s = {}
        self._frontends_refused = {}
        self._long_inputs = {}
        self._long_relaxed_deadline = None
        self._long_admission_deferred = 0
        self._normal_cache = {}
        self._normal_level = None
        self._normal_costs = {width: [] for width in (1, 2, 3, 4)}
        self._chirp_cache = {}
        self._chirp_tried = {}
        self._chirp_headers = {}
        self._chirp_prior_cycles = {}
        self._chirp_sweeps = set()
        self._long_cache = {}
        # A robust hypothesis must never become a normal placement (or vice versa).
        self._robust_long_cache = {}
        self._sf8_cache = {}
        self._sf8_heard = {}
        self._sf8_prepared = {}
        self._sf8_rf_references = {}
        self._long_prepared = {}
        self._long_heads = {}
        self._long_hint = None
        self._long_named = None
        self._long_phase = None
        self._long_generation = getattr(self, '_long_generation', 0)+1
        self._copy_history = {}
        self._sf8_recoveries = {}
        self._normal_baseband = self._short_prefix = None
        self.normal_coherence = 0.
        self.normal_waiting = False
        self.peer_normal_pending = False
        self.peer_normal_grant = None
        self.packet_read = None
        self.close_lease = None
        self.train_lease = None
        self.behind_key = False
        # Keep generations distinct if this receiver is reused for another call.
        self._train_generation = getattr(self, '_train_generation', 0)
        self._response_evidence = {}
        self._answered_generations = {}
        self._scan_audio = np.empty(0, np.float32)
        self._scan_origin = None
        self._scan_cursor = None
        self._scan_after = None
        self._scan_generation = None
        self._scan_generation_number = 0
        self._scan_last_block = None
        self._scan_rescan = None
        self._scan_pending = []
        self._scan_seen = []
        self._scan_eligible = False
        self._scan_misses = 0
        self._scan_missed_due = None
        self._scan_upper_s = SCAN_ALLOWANCE_S
        self._scan_waited = 0., 0

    def _retain_scan(self, audio, origin, carrier_end=None):
        """Queue support only; acquisition is dispatched outside decision work."""
        end = origin + len(audio)
        if not len(audio):
            return
        retained = round(6*self.fs)
        if self._scan_origin is None:
            self._scan_origin = max(origin, end-retained)
            self._scan_audio = audio[self._scan_origin-origin:].copy()
            self._scan_cursor = max(origin, carrier_end or origin)
        else:
            old_end = self._scan_origin + len(self._scan_audio)
            if end > old_end:
                new_origin = max(self._scan_origin, end-retained)
                prior = self._scan_audio[min(len(self._scan_audio),
                                             new_origin-self._scan_origin):]
                if origin > old_end:
                    self.note_gap(old_end, origin)
                gap = np.zeros(max(0, origin-max(old_end, new_origin)), np.float32)
                fresh = audio[max(origin, old_end, new_origin)-origin:]
                self._scan_audio = np.concatenate((prior, gap, fresh))
                self._scan_origin = new_origin
        if self._scan_cursor < self._scan_origin:
            if self._scan_eligible:
                self.live_events.append(dict(event='acquisition coverage lost',
                    begin=self._scan_cursor, end=self._scan_origin))
            self._scan_cursor = self._scan_origin
        if self._scan_after is None:
            self._scan_after = origin
        if carrier_end is not None:
            self._scan_after = max(self._scan_after, carrier_end)
        if self.last_emission:
            self._scan_after = max(self._scan_after, self.last_emission.stream_sample
                                   + round(self.last_emission.duration_s*self.fs))
        self._scan_cursor = max(self._scan_cursor, self._scan_after)
        generation = (self.cfo_hz, tuple(self.capture_gaps), self._emission_revision)
        if generation != self._scan_generation:
            self._scan_generation_number += 1
            if (self._scan_generation is not None and self._scan_last_block is not None
                    and generation[0] != self._scan_generation[0]):
                self._scan_rescan = self._scan_last_block
            self._scan_generation = generation
        self._scan_seen = [s for s in self._scan_seen if s[0] >= self._scan_origin]

    def scan_idle(self, *, now, next_event, critical=False):
        """At most one complete acquisition block, with reserved wall slack.

        The caller supplies the next mandatory capture/read/decision event in
        stream wall samples. CPU time never supplies missing audio.
        """
        if (self.scan != 'incremental' or critical
                or not (self._scan_eligible or self._scan_pending)
                or self._scan_origin is None
                or next_event-now < (self._scan_upper_s+self._scan_wait_s(now))*self.fs):
            return []
        support_end = self._scan_origin + len(self._scan_audio)
        start = max(self._scan_cursor, self._scan_origin, self._scan_after)
        window = round(SCAN_WINDOW_S*self.fs)
        # Fresh chronological work already uses the new carrier and overlaps
        # the previous block. Repeated carrier refinements must not starve it.
        rescan = self._scan_rescan is not None and start+window > support_end
        if rescan:
            start = max(self._scan_rescan, self._scan_origin, self._scan_after)
        end = start + window
        if end > support_end or not self._scan_eligible:
            before = len(self._scan_pending)
            started, began = thread_time(), monotonic()
            result = self._resolve_scan(support_end)
            if len(self._scan_pending) < before:
                elapsed = thread_time()-started
                self.live_events.append(dict(event='word scan extent',
                    support_end=support_end, wall_start=now, next_event=next_event,
                    elapsed_ms=1000*elapsed))
                self._scan_upper_s = max(self._scan_upper_s, elapsed)
                self._scan_waited = max(0., monotonic()-began-elapsed), now
            return result
        started, began = thread_time(), monotonic()
        crop = self._scan_audio[start-self._scan_origin:end-self._scan_origin].copy()
        gaps = self._scan_gaps(crop, start)
        for a, b in gaps:
            crop[a:b] = 0
        allowance = self._scan_upper_s
        hits = p4oracle.word_scan(crop, self.fs, self.cfo_hz, origin=start,
                                 whole=False, gaps=gaps)
        if not rescan:
            self._scan_cursor = start + round(SCAN_STEP_S*self.fs)
        self._scan_rescan = None
        self._scan_last_block = start
        self._scan_pending.extend(hits)
        # Behind schedule already: the next dispatch resolves what this one found.
        late = monotonic()-began >= (next_event-now)/self.fs
        result = [] if late else self._resolve_scan(support_end)
        elapsed = thread_time()-started
        self._scan_upper_s = max(self._scan_upper_s, elapsed)
        self._scan_waited = max(0., monotonic()-began-elapsed), now
        self.live_events.append(dict(event='word scan', begin=start, end=end,
            support_end=support_end, wall_start=now, next_event=next_event,
            generation=self._scan_generation_number,
            allowance_s=allowance, elapsed_ms=1000*elapsed))
        return result

    def _scan_wait_s(self, now):
        """How long the last block was kept waiting for the processor, fading.
        A block's own cost lasts; what else the computer was doing passes, and
        must not end scanning for the call. After a wait of a second there is
        room in a quarter-second slot again before the retained audio runs out."""
        waited, at = self._scan_waited
        return waited*.5**(max(0, now-at)/(SCAN_WAIT_HALVES_S*self.fs))

    def _resolve_scan(self, support_end):
        result, pending = [], []
        spans = None
        for obs in self._scan_pending:
            at = obs.stream_sample
            # Retained context resolves a Y27/body extent at the crop edge.
            horizon_s = .805+WORD_SLACK_S if obs.word in ('Y27', 'BREAKIN') else self._word_horizon(obs)
            horizon = at + round(horizon_s*self.fs)
            if at < max(self._scan_origin, self._scan_after) or any(a < horizon and b > at
                    for a, b in self._scan_absolute_gaps()):
                continue
            if horizon > support_end:
                pending.append(obs)
                continue
            gaps = self._scan_gaps(self._scan_audio, self._scan_origin)
            if spans is None:
                spans = p4oracle.bursts(self._scan_audio, self.fs, gaps=gaps)
            extent = p4oracle._extent(self._scan_audio, self.fs,
                (at-self._scan_origin)/self.fs, word=obs.word, gaps=gaps, spans=spans)
            supported = (extent is None and obs.word == 'V27' and not obs.weak and not obs.provisional
                and p4oracle._word_span_supported(self._scan_audio, self.fs,
                    at-self._scan_origin, obs.cfo_hz, gaps, spans=spans))
            obs = replace(obs, extent_s=extent, word_span_supported=supported)
            qualification = (obs.word, obs.weak, obs.unexpected,
                             extent is not None and extent > .50,
                             obs.word == 'V27' and extent is not None and extent < .240,
                             supported)
            if any(abs(at-s) <= round(.010*self.fs) and q == qualification
                   for s, q in self._scan_seen):
                continue
            self._scan_seen.append((at, qualification))
            self._emit(self._ladder_word(obs, support_end), result,
                       self._scan_audio, self._scan_origin, whole=True)
        self._scan_pending = pending
        return result

    def _scan_absolute_gaps(self):
        margin = round(p4rx.MATCHED_DELAY*self.fs/p4rx.SAMPLE_RATE)
        return [(a-margin, b+margin) for a, b in self.capture_gaps +
            [(e.stream_sample, e.stream_sample+round(e.duration_s*self.fs))
             for e in self.emissions]]

    def _scan_gaps(self, audio, origin):
        return [(max(0, a-origin), min(len(audio), b-origin))
                for a, b in self._scan_absolute_gaps()
                if a < origin+len(audio) and b > origin]

    def enable_hold(self):
        from .p4hold import BreakinHold

        if self.hold is None:
            self.hold = BreakinHold(self.fs, self.timing)
            self._body_heads.update((o.stream_sample, o) for o in self.observations
                                    if o.word == 'Y27')
        if self.expected_words is None:
            self.expected_words = set(('X27', 'Y27', 'Z27', 'V27', 'T27', 'U27', 'W27'))

    @property
    def _emission_lookback_s(self):
        return 10*self.timing.cycle_s + WORD_SLACK_S

    def _placed_words(self):
        own = self.clock and any(
            em.role == Role.ISS and self.timing.in_window(
                self.clock.next_due-em.stream_sample-round(self.timing.theirs(em.kind)*self.fs), self.fs)
            for em in self.emissions)
        lease = self.close_lease
        close_slot = (lease is not None and self.clock is not None
                      and lease.first - round(.035*self.fs) <= self.clock.next_due <= lease.expiry)
        train_slot = (self.train_lease is not None and self.clock is not None
                      and self.train_lease.first - round(.035*self.fs) <= self.clock.next_due
                      <= self.train_lease.first
                      + self.train_lease.max_slot*round(self.timing.cycle_s*self.fs)
                      + round(.035*self.fs))
        return self.expected_words if own or close_slot or train_slot or len(self._peer_heads) >= 2 else None

    def _train_target(self, obs):
        lease = self.train_lease
        if (lease is None or obs.kind != Kind.WORD or obs.word not in lease.words
                or obs.stream_sample > lease.expiry):
            return None
        cycle = round(self.timing.cycle_s*self.fs)
        slot = round((obs.stream_sample-lease.first)/cycle)
        # A word whose read was put off behind the key of the train's next
        # copy answers the copy before it: refused, an acknowledgement read
        # late was never acted on. That key is the gap at the word's tail and
        # no loss within it.
        earliest = (-1 if self.behind_key
                    and lease.active - cycle >= lease.root - round(.035*self.fs) else 0)
        if (not earliest <= slot <= lease.max_slot
                or not self.timing.in_window(obs.stream_sample-lease.first-slot*cycle, self.fs)
                or any(a < obs.stream_sample+round(.275*self.fs) and b > obs.stream_sample
                       and not (slot < 0 and a <= lease.active <= b)
                       for a, b in self.capture_gaps)):
            return None
        return lease.active, lease.generation, slot

    def arm_close_lease(self, emission, *, end):
        first = emission + round(self.timing.theirs(Kind.SHORT)*self.fs)
        self.close_lease = CloseLease(emission, first,
            min(end, first + round((2*self.timing.cycle_s+.810)*self.fs)))

    def revoke_train(self):
        if self.train_lease is not None:
            self.train_lease = None
            self._train_generation += 1

    def _close_target(self, obs):
        lease = self.close_lease
        if (lease is None or obs.kind not in (Kind.WORD, Kind.BODY)
                or obs.kind == Kind.WORD and obs.word not in (None, 'BREAKIN', 'Y27')
                or obs.stream_sample > lease.expiry):
            return None
        cycle = round(self.timing.cycle_s*self.fs)
        slot = round((obs.stream_sample-lease.first)/cycle)
        if (not 0 <= slot <= 2 or slot and lease.first_request is None
                or not self.timing.in_window(obs.stream_sample-lease.first-slot*cycle, self.fs)
                or any(a < obs.stream_sample+round(.500*self.fs) and b > obs.stream_sample
                       for a, b in self.capture_gaps)):
            return None
        if slot == 0 and lease.first_request is None:
            lease.first_request = obs.stream_sample
        return lease.emission

    def _word_gap_adjustment(self, em):
        extra = self.timing.after_our_word(Kind.LONG) - self.timing.after_our_word(Kind.SHORT)
        if extra and em.current_slot is not None:
            packet = self._classification(em.current_slot)
            if packet is not None and packet.kind in (Kind.LONG, Kind.CHIRP):
                return extra
        return 0.

    def _packet_after_word(self, kind=Kind.SHORT):
        return self.timing.after_our_word(kind) + .005

    def peer_is_near(self):
        """Whether the peer's measured answers to our words, 0.325 s after them
        as keyed, leave its next one inside the ordinary window."""
        gaps = self.turnarounds.get('word', ())
        return len(gaps) >= 3 and max(gaps) <= self.timing.after_our_word(Kind.SHORT)+WORD_SLACK_S/2

    def _response_late(self, em):
        if self.stock_requests and em.kind == Kind.WORD and em.word == 'Y27':
            return max(self.response_late_s, REQUEST_RESPONSE_LATE_S)
        if em.role == Role.IRS:
            return WORD_SLACK_S
        return (max(self.response_late_s, LONG_RESPONSE_LATE_S)
                if em.kind in (Kind.LONG, Kind.CHIRP) else self.response_late_s)

    def _response_target(self, obs):
        for em in reversed(self.emissions):
            if not em.current_slot_accepted:
                continue
            if self.stock_requests and em.kind == Kind.WORD and em.word == 'Y27':
                after = self.timing.peer_key(Kind.SHORT)
            elif em.role == Role.IRS:
                after = self._packet_after_word() + self._word_gap_adjustment(em)
            else:
                after = self.timing.theirs(em.kind)
            if (self._close_grant_word and em is self.last_emission
                    and obs.kind == Kind.WORD and obs.word == 'V27'
                    and self.timing.in_window(obs.stream_sample - em.stream_sample
                                              - round(self.timing.theirs(Kind.SHORT)*self.fs), self.fs)):
                return em.stream_sample
            delta = obs.stream_sample - em.stream_sample - round(after * self.fs)
            late = self._response_late(em) + self.timing.path_s
            if -round(.035 * self.fs) <= delta <= round(late * self.fs):
                if em.train and obs.kind == Kind.WORD and self._train_target(obs) is None:
                    head = (obs.provisional and obs.word in (None, 'BREAKIN')
                            and not any(a < obs.stream_sample+round(.275*self.fs)
                                        and b > obs.stream_sample
                                        for a, b in self.capture_gaps))
                    if not head:
                        continue
                if self.close_lease is not None and self.close_lease.emission == em.stream_sample:
                    if obs.kind == Kind.WORD and obs.word not in (None, 'BREAKIN', 'Y27'):
                        return (None if any(a < obs.stream_sample+round(.500*self.fs)
                                            and b > obs.stream_sample
                                            for a, b in self.capture_gaps) else em.stream_sample)
                    return self._close_target(obs)
                return em.stream_sample
        train = self._train_target(obs)
        return train[0] if train else self._close_target(obs)

    def _live(self, reg):
        obs = reg.observation
        if reg.outcome in (Registered.DUPLICATE, Registered.EXPIRED, Registered.CONTRADICTED):
            if (reg.outcome != Registered.DUPLICATE and reg.replaced and reg.replaced.provisional
                    and not (reg.replaced.kind == Kind.LONG and reg.replaced.placed)):
                self.live_onsets = [s for s in self.live_onsets
                                    if abs(s-reg.replaced.stream_sample) > self.fs//100]
            if reg.outcome != Registered.CONTRADICTED:
                return
        # A header or partial envelope does not prove a complete long body,
        # even on an established peer raster or measured turnaround.
        if obs.kind == Kind.LONG and obs.provisional and not obs.placed:
            return
        structure = (obs.kind == Kind.WORD or obs.frame is not None
                     or obs.kind == Kind.LONG or obs.kind == Kind.SHORT and (
                         obs.header in ('A', 'B') or obs.placed and obs.value is not None
                         and obs.walsh_peak is not None and obs.walsh_peak >= p4oracle.ROBUST_BLOCK_KNEE)
                     or obs.kind == Kind.NORMAL and obs.lattice >= (
                         (.35 if self.peer_onset is None else .30) if obs.placed else .33))
        if not structure:
            return
        at = obs.stream_sample
        word_live = (obs.kind == Kind.WORD and not obs.provisional and not obs.weak
                and not obs.unexpected and obs.word is not None
                and (self.expected_words is None or obs.word in self.expected_words))
        live = False
        watch = self.peer_watch
        passive_packet = (watch is not None and watch.passive
                          and self._watch_read_generation == watch.generation
                          and obs.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP))
        if (watch is not None and (passive_packet or
                reg.peer_watch_generation == watch.generation and obs.kind in (Kind.LONG, Kind.CHIRP))
                and obs.frame is not None
                and not obs.provisional and not obs.weak and not obs.unexpected):
            # Rule 1 / K4MSU-40 12-17 44.109-49.109: a checked
            # peer packet is live beside the independent ISS word clock.
            live |= abs(at-watch.clock.next_due) <= round(.035*self.fs)
        if reg.responds_to is not None:
            em = next(e for e in self.emissions if e.stream_sample == reg.responds_to)
            key = 'word' if em.role == Role.IRS else 'long' if em.kind in (Kind.LONG, Kind.CHIRP) else 'short'
            samples = self.turnarounds.setdefault(key, [])
            tau = (at-em.stream_sample)/self.fs
            if key == 'word':
                # Store all word gaps on the short raster for the median.
                tau -= self._word_gap_adjustment(em)
            lease = self.close_lease
            if lease is not None and lease.emission == em.stream_sample and lease.first_request is not None:
                slot = round((at-lease.first)/round(self.timing.cycle_s*self.fs))
                if 0 <= slot <= 2:
                    tau -= slot*self.timing.cycle_s
            if reg.response_slot is not None and (lease is None or lease.emission != em.stream_sample):
                tau -= reg.response_slot*self.timing.cycle_s
            timely = not samples or abs(tau-np.median(samples)) <= .010
            eligible = (obs.kind == Kind.WORD and (
                self.expected_words is None or obs.word in self.expected_words)
                or obs.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP) and obs.frame is not None)
            live |= timely or eligible
            if eligible and not obs.provisional:
                identity = (key, reg.responds_to)
                if not timely:
                    self.live_events.append(dict(event='off-turnaround', at=at, tau=tau))
                if not obs.weak and identity not in self._tau_seen:
                    self._tau_seen.add(identity)
                    samples.append(tau)
                    del samples[:-5]
        if self.peer_onset is not None:
            cycle = self.clock.cycle_s if self.clock else self.timing.cycle_s
            k = round((at-self.peer_onset)/(cycle*self.fs))
            live |= abs(at-self.peer_onset-round(k*cycle*self.fs)) <= round(.010*self.fs)
        if (obs.kind == Kind.LONG and obs.placed and self.clock is not None
                and self.clock.expects == Expect.PACKET and self.clock.cycle_s == self.timing.period(Kind.LONG)):
            # The preceding short remains peer_onset until a long CRC passes.
            # A placed long on the adopted packet clock is still live carrier.
            live |= abs(at-self.clock.next_due) <= round(self.clock.slack_s*self.fs)
        if self.peer_onset is None and self.last_emission is None and obs.word == 'Y27':
            live = True
        # Carrier/placement still owns receive timing, but only a checked
        # peer word or packet interrupts the stock no-decode run. The
        # recorded robust value can decode even with an unread A/B header.
        # A packet's CRC needs no phase: K4MSU-80 12-11 04:26Z 39.760 decoded
        # off a raster ten unread slots old.
        decoded = (not obs.provisional and not obs.weak and not obs.unexpected
                   and (word_live or obs.frame is not None
                        or live and obs.kind == Kind.SHORT and obs.placed
                        and obs.value is not None and obs.walsh_peak is not None
                        and obs.walsh_peak >= p4oracle.ROBUST_BLOCK_KNEE))
        if decoded and not any(abs(at-s) < self.fs//10 for s in self.decoded_onsets):
            self.decoded_onsets.append(at)
            # A caller's opening shorts do not show that it hears us.
            self.peer_read |= obs.kind != Kind.SHORT
        if live or word_live:
            if not any(abs(at-s) < self.fs//10 for s in self.live_onsets):
                self.live_onsets.append(at)
            if live and not obs.provisional and not (obs.kind == Kind.NORMAL and obs.frame is None
                                            and self.peer_onset is None):
                if self._peer_heads and abs(at-self._peer_heads[-1]) >= self.fs//10:
                    delta = (at-self._peer_heads[-1])/self.fs
                    if abs(delta-round(delta/self.timing.cycle_s)*self.timing.cycle_s) > .010:
                        self._peer_heads.clear()
                if not self._peer_heads or abs(at-self._peer_heads[-1]) >= self.fs//10:
                    self._peer_heads.append(at)
                    del self._peer_heads[:-2]
                self.peer_onset = at

    def restart_silence(self, cycles=0):
        self.silent_cycles = cycles
        self._silent_shorts = cycles*self._cycle_shorts()

    def _cycle_shorts(self):
        return round((self.clock.cycle_s if self.clock else self.timing.cycle_s)/self.timing.cycle_s)

    def silence_limit(self):
        """The silent cycle that ends the link at the present cadence, or None."""
        if not self.peer_read:
            return UNANSWERED_CYCLES
        if self.max_error == MAX_ERROR_OFF:
            return None
        left = max(self.max_error + 1 - self._silent_shorts, 0)
        return self.silent_cycles + -(-left//self._cycle_shorts())

    def peer_lost(self):
        limit = self.silence_limit()
        return limit is not None and self.silent_cycles >= limit

    def silence_text(self):
        return f'{self.silent_cycles}/{self.silence_limit() or "-"}'

    def finish_cycle(self, onset):
        if self._counted_cycle is not None and onset <= self._counted_cycle + self.fs//10:
            return self.silent_cycles
        self._counted_cycle = onset
        self.completed_cycles += 1
        # Consume each decode once, in its physical cycle, including a word
        # on the answer phase beside the packet clock. Catch-up must not use
        # a later decode to forgive earlier empty slots.
        cycle = round((self.clock.cycle_s if self.clock else self.timing.cycle_s)*self.fs)
        through = onset+cycle-self.fs//10
        decoded = max((at for at in self.decoded_onsets if at < through), default=-1)
        live = decoded > self._counted_live_onset
        self._counted_live_onset = max(self._counted_live_onset, decoded)
        if live:
            self.restart_silence()
        else:
            self.silent_cycles += 1
            self._silent_shorts += self._cycle_shorts()
        return self.silent_cycles

    def _masked(self, onset):
        # Rule 1 / K4MSU-40 12-17 40.359: a previous head projected
        # through our ladder/chirps cannot excuse another empty answer slot.
        return any(o.placed and not o.weak and not o.unexpected
                   and o.kind != Kind.WORD
                   and abs(o.stream_sample-onset) <= round(.035*self.fs)
                   and any(em.stream_sample <= o.stream_sample
                           < em.stream_sample+round(em.duration_s*self.fs)
                           for em in self.emissions)
                   for o in self.observations)

    def _trim_emissions(self, at):
        audio_floor = at-round(6*self.fs)
        cutoff = audio_floor-round(self._emission_lookback_s*self.fs)
        margin = round(p4rx.MATCHED_DELAY*self.fs/p4rx.SAMPLE_RATE)
        # Retained audio can still contain replies to the ten-slot train lease.
        retained = []
        for em in self.emissions:
            if (em.stream_sample >= cutoff
                    or em.stream_sample+round(em.duration_s*self.fs)+margin >= audio_floor):
                retained.append(em)
            else:
                self._had_irs_emission |= em.role == Role.IRS
        if len(retained) != len(self.emissions):
            self.emissions[:] = retained
            self._emission_revision += 1

    def note_emission(self, em, *, close_grant=False, peer_request=None):
        # Opening handoff can submit probe keys already evicted from the window.
        if (self.last_emission is not None and em.stream_sample
                < self.last_emission.stream_sample-round((6+self._emission_lookback_s)*self.fs)):
            return
        potential_grant = (em.kind == Kind.BODY and em.role == Role.ISS
                           and em.packet_reply and not em.train and not em._close_grant)
        if potential_grant:
            clock = self.clock
            predecessor, generation = self.last_emission, self._train_generation
            short_packet = (self.admitted and self.expected and clock is not None
                            and clock.expects == Expect.PACKET and clock.cycle_s == self.timing.cycle_s
                            and self._watch_read_generation is None)
            due = clock.next_due if clock is not None else None
            onset, heads = self.peer_onset, tuple(self._peer_heads)
        close_grant = close_grant or em._close_grant
        if em.role == Role.ISS:
            self._granted_request = None
        if peer_request is not None:
            # Row 26/rule 1: the granted peer keeps its request's 1.25 s raster.
            self._granted_request = peer_request
        if em.role == Role.ISS or close_grant or peer_request is not None:
            self.invalidate_long_phase()
            self._announced_short = None
        self.close_lease = None
        if em.train and em.role == Role.ISS and em.kind in (Kind.SHORT, Kind.BODY):
            previous = self.train_lease
            cycle = round(self.timing.cycle_s*self.fs)
            phase = (em.stream_sample-(previous.root if previous else 0)) % cycle
            same = (previous is not None and em.train_root == previous.root
                    and em.kind == previous.kind and previous.active < em.stream_sample <= previous.expiry
                    and min(phase, cycle-phase) <= round(.035*self.fs))
            if not same:
                self._train_generation += 1
                root = em.stream_sample
                expiry = root + round(10*self.timing.cycle_s*self.fs)
            else:
                root, expiry = previous.root, previous.expiry
            self.train_lease = TrainLease(
                self._train_generation, root, em.stream_sample,
                em.stream_sample+round(self.timing.theirs(Kind.SHORT)*self.fs), expiry,
                em.kind,
                em.train_words or frozenset(('X27', 'T27', 'W27', 'Z27', 'Y27')))
        else:
            self.train_lease = None
            self._train_generation += 1
        self._close_grant_word = close_grant
        if not any(e.stream_sample == em.stream_sample for e in self.emissions):
            self.emissions.append(em)
            self._emission_revision += 1
        self._trim_emissions(em.stream_sample)
        if self.hold and em.current_slot_accepted:
            retained_body = (self.hold.kind == 'body' and self.hold.frame is not None
                and self.hold.frame.status.protocol == 0
                and em.kind == Kind.WORD and em.role == Role.IRS
                and self.last_emission is not None and self.last_emission.kind == Kind.WORD
                and self.last_emission.role == Role.IRS and em.word == self.last_emission.word)
            # Row 35b: repeating the taking word leaves the same body current.
            # Its validated reference still resolves a faded copy after that
            # ACK (K4MSU 12-17 305.904); a changed word retires it.
            if not retained_body:
                self.hold.reset('our key')
            self._body_heads.clear()
        self.last_emission = em
        self.grant_emission_context = (GrantEmissionContext(
            em, self.observations, self._train_generation, predecessor,
            generation, due, bool(short_packet), onset, heads)
            if potential_grant else None)
        self.expected = True
        if em.current_slot_accepted:
            for obs in self.observations:
                if (obs.provisional and (em.current_slot is None
                        or abs(obs.stream_sample-em.current_slot) < self.fs//10)):
                    if obs.stream_sample not in self._answered:
                        evidence = self._response_evidence.get(obs.stream_sample)
                        if evidence is not None:
                            self._answered_generations[obs.stream_sample] = (
                                evidence[0], self._train_generation)
                    self._answered.setdefault(obs.stream_sample, em.stream_sample)
        long = em.kind in (Kind.LONG, Kind.CHIRP)
        request = (self.stock_requests and (em.kind == Kind.WORD and em.word == 'Y27'
                   or em.kind == Kind.BODY and em.role == Role.ISS and em.packet_reply))
        peer_long = (
            em.role == Role.IRS and peer_request is None and not request
            and (self.peer_watch is not None and self.peer_watch.clock.cycle_s == self.timing.period(Kind.LONG)
                 or self.clock is not None and self.clock.cycle_s == self.timing.period(Kind.LONG))
        )
        # Rows 22/26/29/30: a request occupies the answer slot; WS8EOC
        # 16:15Z's Y27 51.885 draws V27 52.810, not a packet at 52.210.
        if request:
            after = self.timing.peer_key(Kind.SHORT)
        elif close_grant:
            after = self._packet_after_word()
        elif em.role == Role.IRS:
            measured = self.turnarounds.get("word")
            after = (float(np.median(measured)) if measured else self._packet_after_word())
            after += self._word_gap_adjustment(em)
        else:
            after = self.timing.theirs(em.kind)
        next_due = em.stream_sample + round(after * self.fs)
        if em.role == Role.IRS and not close_grant and not request:
            if self._granted_request is not None:
                cycle = round(self.timing.cycle_s*self.fs)
                elapsed = em.stream_sample-self._granted_request
                next_due = self._granted_request+(elapsed//cycle+1)*cycle
            # A request read only at its Y27 head is a packet on its own raster.
            packets = [o for o in self.observations
                       if not o.provisional and o.stream_sample <= em.stream_sample
                       and (self._granted_request is None or o.stream_sample >= self._granted_request)
                       and (o.frame is not None or o.kind == Kind.SHORT
                            or o.word == 'Y27' and not o.weak and not o.unexpected)]
            if packets:
                peer = max(packets, key=lambda o: o.stream_sample)
                anchor = peer.stream_sample
                raster_long = peer.kind in (Kind.LONG, Kind.CHIRP)
                if em.word == 'X27' and peer.frame is not None and peer.frame.status.protocol == 1:
                    # A goodbye can repeat here, but v37 can occupy any short slot.
                    peer_long = False
                if (em.word == 'U27' and peer.kind == Kind.SHORT
                        and (peer.value or 0) >= 48 and not peer.weak and not peer.unexpected
                        and peer.stream_sample == em.current_slot):
                    # Row 4/rule 1: each U27 calls for a long-class packet,
                    # even if a short read ended the preceding long wait.
                    peer_long = True
                    if self._announced_short is None or self._announced_short[0] != peer.value:
                        self._announced_short = peer.value, peer.stream_sample
                if peer_long and peer.kind == Kind.SHORT and (peer.value or 0) >= 48:
                    # Row 4: chirps start 1.256 s after their short, longs
                    # 1.250; unread copies keep that onset (rule 1).
                    step = (self.timing.cycle_s + .006) if 52 <= peer.value < 56 else self.timing.cycle_s
                    if self._announced_short is not None and self._announced_short[0] == peer.value:
                        anchor = self._announced_short[1]
                    anchor, raster_long = anchor + round(step*self.fs), True
                cycle = round((self.timing.period(Kind.LONG) if raster_long else self.timing.cycle_s)*self.fs)
                elapsed = em.stream_sample-anchor
                next_due = anchor+(elapsed//cycle+1)*cycle
        self.clock = Clock(
            Expect.PACKET if em.role == Role.IRS and not request else Expect.WORD,
            next_due,
            after,
            self.timing.period(Kind.LONG) if long or peer_long else self.timing.cycle_s,
            self.cfo_hz or 0.0,
            slack_s=self.timing.path_s + (WORD_SLACK_S if close_grant
                     else max(self.response_late_s, REQUEST_RESPONSE_LATE_S) if request
                     else self._response_late(em)),
        )

    def sync_peer_watch(self, watch, *, receiving=False):
        """Turn admission owns authority; unread slots never create authority."""
        old = self.peer_watch
        if watch is None:
            # Rule 1 / K4MSU-40 12-17 44.109-79.109: ISS still
            # listens for the peer's short/long packets on its packet raster.
            if (self.stock_requests and not receiving and self.last_emission is not None
                    and self.last_emission.role == Role.ISS):
                if old is not None and old.passive:
                    return
                packets = [o for o in self.observations if o.kind != Kind.WORD
                           and (o.frame is not None or _decoded_short(o))
                           and not o.provisional and not o.weak and not o.unexpected]
                if packets:
                    peer = max(packets, key=lambda o: o.stream_sample)
                    cycle_s = self.timing.period(peer.kind)
                    cycle = round(cycle_s*self.fs)
                    due = peer.stream_sample + max(1,
                        (self.last_emission.stream_sample-peer.stream_sample)//cycle)*cycle
                    self.peer_watch = PeerPacketWatch(-self._emission_revision, peer.stream_sample,
                        Clock(Expect.PACKET, due, self._packet_after_word(peer.kind), cycle_s, peer.cfo_hz), 0, None,
                        (peer.stream_sample, cycle), (peer.stream_sample, cycle), passive=True)
                    return
            self.peer_watch = None
            if receiving and self._watch_read_generation is not None and self.clock is not None:
                self.clock = replace(self.clock)
            return
        if old is None or old.generation != watch.generation:
            kind = Kind.LONG if watch.cycle == round(self.timing.period(Kind.LONG)*self.fs) else Kind.SHORT
            clock = Clock(Expect.PACKET, watch.onset+watch.cycle, self._packet_after_word(kind),
                          watch.cycle/self.fs, watch.cfo_hz)
            self.peer_watch = PeerPacketWatch(watch.generation, watch.onset, clock,
                                             watch.attempts, watch.last_attempt,
                                             (watch.onset, watch.cycle),
                                             (watch.onset, watch.cycle))
            if receiving and self.clock is not None and (
                    self.clock.expects == Expect.WORD or self._watch_read_generation is not None):
                self.clock = replace(clock, next_due=watch.onset)
        else:
            old.attempts, old.last_attempt = watch.attempts, watch.last_attempt

    def _protect_peer_packet(self, onset, kind, *, checked=False):
        """Retain physical acquisition separately from CRC-qualified ownership.

        A long's header holds the long raster before any CRC. Short timing
        needs a decoded packet or the full short training and header.
        """
        watch = self.peer_watch
        long = kind in (Kind.LONG, Kind.CHIRP)
        if (watch is None or self.clock is None or self.clock.expects != Expect.PACKET
                or self._watch_read_generation not in (None, watch.generation)
                or abs(onset-watch.clock.next_due) > round(.100*self.fs)
                or not (long or checked)):
            return
        cycle_s = self.timing.period(Kind.LONG) if long else self.timing.cycle_s
        if not self._locate_peer_packet(watch, onset, round(cycle_s*self.fs)):
            return
        if watch.acquired_raster is not None and onset < watch.acquired_raster[0]-round(.035*self.fs):
            return
        watch.acquired_raster = onset, round(cycle_s*self.fs)
        watch.clock.cycle_s = cycle_s
        watch.heard_on = None
        watch.long_head = onset if long else None

    def _short_ends_long(self, onset):
        """A word or short the peer keyed and we decoded is no long, and none
        runs under it: the watch's long expectation ends there (WS8EOC-80
        12-12 04:48Z: our request covered its normal at 28.512, held as an
        unheard long, and its V27s every 1.25 s from 30.361 were refused
        answers on a 3.75 s grid)."""
        watch, long, cycle = self.peer_watch, round(self.timing.period(Kind.LONG)*self.fs), round(self.timing.cycle_s*self.fs)
        if watch is None or not any(c == long for _, c in watch.answer_candidates):
            return
        if not self._locate_peer_packet(watch, onset, cycle):
            return
        watch.acquired_raster, watch.heard_on, watch.long_head = (onset, cycle), None, None
        # The watch reads on from the short's own raster.
        watch.clock.next_due = onset + cycle*max(1, round((watch.clock.next_due-onset)/cycle))
        watch.clock.cycle_s = self.timing.cycle_s

    def _locate_peer_packet(self, watch, onset, cycle):
        """A placed head resolves older hypotheses, never newer evidence."""
        slack = round(.035*self.fs)
        if watch.located_raster is not None and onset < watch.located_raster[0]-slack:
            return False
        watch.located_raster = onset, cycle
        later = tuple(r for r in watch.answer_candidates
                      if r[0] >= onset+self.timing.packet_span(cycle, self.fs))
        watch.answer_candidates = later or ((onset, cycle),)
        watch.answer_raster = max(watch.answer_candidates)
        return True

    def _robust_peer_head(self, z, nominal, cfo):
        """Locate the SF16 header shared by SL2, SL3 and SL4, without a CRC.

        Despreading alone also locks inside a body. Require its twenty-symbol
        header's differential pattern before resolving any onset uncertainty.
        """
        matched = p4rx.matched_filter(z*np.exp(-2j*np.pi*cfo*np.arange(len(z))/28800))
        starts = nominal+p4short.WIDE
        indices = starts[:, None]+128+16*np.arange(320)
        chips = matched[indices].reshape(len(starts), 20, 16)
        symbols = chips @ p4rx.SPREAD16.conj()/16
        fraction = (abs(symbols)**2).sum(1)*16/np.maximum((abs(chips)**2).sum((1, 2)), 1e-30)
        differential = symbols[:, 1:]*symbols[:, :-1].conj()
        differential /= np.maximum(abs(differential), 1e-30)
        templates = np.array([p4robustlongtx.header_symbols(k) for k in p4robustlongtx.HEADER_STEPS])
        steps = templates[:, 1:]*templates[:, :-1].conj()
        scores = abs(differential @ steps.conj().T).max(1)/19
        scores[fraction < p4oracle.ROBUST_FRACTION_KNEE] = 0
        best = int(scores.argmax())
        return int(starts[best]) if scores[best] >= .85 else None

    def _heard(self, audio, origin, start, end):
        """In-band power of each 30 ms heard of [start, end), or None where
        under 120 ms of it was heard.

        We are deaf under our own emissions, from 30 ms ahead of each to the
        receiver's 60 ms return from it; the reading goes around them.
        """
        fs, block = self.fs, round(.030*self.fs)
        start, end = max(start, origin), min(end, origin+len(audio))
        if any(a < end and b > start for a, b in self.capture_gaps):
            return None
        deaf = sorted((e.stream_sample-block, e.stream_sample+round((e.duration_s+.060)*fs))
                      for e in self.emissions)
        powers, at = [], start
        for a, b in (*deaf, (end, end)):
            if min(a, end)-at >= block:
                powers.append(_band_power(audio[at-origin:min(a, end)-origin], fs))
            at = max(at, min(b, end))
        if at == end and end-start >= block and not any(a < end <= b for a, b in deaf):
            # Energy returning in the last instants must not drown in a 30 ms
            # mean: the final 30 ms is also read in 10 ms parts.
            powers.append(_band_power(audio[end-block-origin:end-origin], fs, block//3))
        powers = np.concatenate(powers) if powers else np.empty(0)
        return powers if len(powers) >= 4 else None

    def hear_peer_extent(self, watch, audio, origin, onset=None):
        """Whether a burst may be on the air from a watched onset.

        A wrong "off" keys over the peer; a wrong "on" costs answer slots. So
        off has to be proven. The peer's checked packets still in the capture
        give its level and, from their answer gaps, the channel floor; their
        midpoint divides the two.

        Off is an onset with nothing over that midpoint in all that was heard
        from it to the next onset, at least through its answer gap. A quiet
        stretch proves nothing where energy resumes, and no reading short of
        a CRC makes a burst a short. Whatever the capture cannot show is on.

        On protects a full long from that onset. Every onset is read for
        itself: what came before it never shortens what it protects, so the
        hold is the latest onset heard on.
        """
        fs = self.fs
        onset = watch.clock.next_due if onset is None else onset
        # A long capture can pass several short reader horizons. Locate every
        # heard head before consulting the cached extent verdict, so a later
        # packet can establish its own grid even with interference ahead of it.
        prefix, support = round(.050*fs), round(.875*fs)
        if (onset-prefix >= origin and onset+support <= origin+len(audio)
                and (watch.located_raster is None or onset > watch.located_raster[0]+round(.035*fs))
                and not any(a < onset+support and b > onset for a, b in self.capture_gaps)
                and not any(e.stream_sample < onset+support
                            and e.stream_sample+round((e.duration_s+.060)*fs) > onset
                            for e in self.emissions)):
            z = p4rx.audio_to_baseband(audio[onset-prefix-origin:onset+support-origin], fs)
            nominal = round(.050*28800)+p4short.GEOM
            placed = p4short.place_short(z, nominal, watch.clock.cfo_hz, acquisition=True)
            robust = self._robust_peer_head(z, nominal-p4short.GEOM, watch.clock.cfo_hz)
            if robust is not None or placed is not None and placed[0] >= p4short.NORMAL_ACQUIRE_KNEE:
                offset = robust-(nominal-p4short.GEOM) if robust is not None else placed[1]-nominal
                head = onset+round(offset*fs/28800)
                # Preserve the watched onset within ordinary placement tolerance.
                head = onset if abs(head-onset) <= round(.035*fs) else head
                self._locate_peer_packet(watch, head, round(self.timing.period(Kind.LONG)*fs))
        if onset in watch.verdicts:
            return watch.verdicts[onset]
        if any(_decoded_short(o) and abs(o.stream_sample-onset) <= round(.035*fs)
               for o in self.observations):
            # A decoded word or short is its own extent, not a long.
            watch.verdicts[onset] = False
            self.live_events.append(dict(event='peer extent', at=onset, reason='decoded short',
                                         runs_on=False, answer_candidates=watch.answer_candidates))
            return False
        block = round(.030*fs)
        checked = {o.stream_sample: o.stream_sample+round((3.345 if o.kind in (Kind.LONG, Kind.CHIRP) else .845)*fs)
                   for o in self.observations
                   if o.stream_sample < onset-fs//2 and not o.weak and not o.provisional
                   and (o.frame is not None
                        or o.kind == Kind.SHORT and o.placed and o.value is not None)}
        known = [(float(np.median(body)), float(_band_power(audio[gap-origin:gap+block-origin], fs)[0]))
                 for at, gap in checked.items() if gap+block <= origin+len(audio)
                 and (body := self._heard(audio, origin, at+round(.060*fs), at+round(.780*fs))) is not None]
        if known:
            # The watch keeps this past the capture's six seconds.
            watch.reference = (float(np.median([body for body, _ in known])),
                               float(np.mean([gap for _, gap in known])))
        level, floor = watch.reference or (0., 0.)
        midpoint = (level*floor)**.5
        # Under 2 dB of peer over channel the two cannot be told apart.
        told = level >= 1.6*floor and level > 0
        following = onset+round(self.timing.cycle_s*fs)
        start = onset+round(.060*fs)
        # A request can cover the long's head. Its own capture gap says
        # nothing about the part we can hear after returning to receive.
        em = self.last_emission
        if (watch.clock.cycle_s == self.timing.period(Kind.LONG) and em is not None
                and em.kind == Kind.BODY and em.stream_sample < onset):
            start = max(start, em.stream_sample+round((em.duration_s+.060)*fs))
        end = following + round(.060*fs)
        slot = self._heard(audio, origin, start, end) if told else None
        through = origin+len(audio) >= onset+round(.875*fs)
        if told and through and slot is None:
            # Silence between request copies rules out a continuing long.
            # Energy in that fragment alone cannot locate a new burst.
            for em in reversed(self.emissions):
                if em.stream_sample < onset:
                    if em.kind == Kind.BODY and em.stream_sample+round(em.duration_s*fs) > onset:
                        tail = em.stream_sample+round((em.duration_s+.060)*fs)
                        quiet = self._heard(audio, origin, max(start, tail), end)
                        if quiet is not None and quiet.max() <= midpoint:
                            slot = quiet
                    break
                for a, b in self.capture_gaps:
                    if onset + support <= a <= em.stream_sample < b:
                        end = min(end, a)
        on = bool(slot is None or not through or slot.max() > midpoint)
        row = dict(event='peer extent', at=onset,
                   reason='empty' if not on else 'unheard' if slot is None or not through else 'burst')
        if slot is not None:
            row['peak_db'] = round(float(10*np.log10(max(slot.max(), 1e-30)/max(floor, 1e-30))), 1)
        held = watch.heard_on
        # Rule 1 / WS8EOC 19:02Z: a long prekey lead can precede the
        # extent horizon, but RF already measured there still bars a key.
        watch.burst |= slot is not None and bool(slot.max() > midpoint)
        if on:
            # Without a placed head this can be a continuation or a newer
            # burst of any kind. Retain both possible latest onsets. A known
            # long's interior energy supplies no additional onset hypothesis.
            located = watch.located_raster
            heard_burst = slot is not None and through and slot.max() > midpoint
            if ((heard_burst or watch.answer_raster is None
                 or watch.answer_raster[1] != round(self.timing.period(Kind.LONG)*fs))
                    and (located is None or onset >= located[0]+self.timing.packet_span(located[1], fs))):
                candidate = onset, round(self.timing.period(Kind.LONG)*fs)
                candidates = tuple(r for r in watch.answer_candidates if r[1] == candidate[1])
                if located is not None:
                    candidates = tuple(r for r in candidates if r[0] > located[0]+round(.035*fs))
                if (not candidates and located is None and watch.answer_raster is not None
                        and watch.answer_raster[1] == candidate[1]):
                    candidates = (watch.answer_raster,)
                # Equal phases impose the same grid; retain only their latest
                # onset, including when admission reads slots newest first.
                same = tuple(r for r in candidates if (onset-r[0]) % candidate[1] == 0)
                candidate = max((*same, candidate))
                candidates = tuple(r for r in candidates if (onset-r[0]) % candidate[1])
                watch.answer_candidates = tuple(sorted((*candidates, candidate)))
                watch.answer_raster = max(watch.answer_candidates)
            # The peer starts nothing inside its own placed long. An unread
            # chirp's tail at onset+2.5 is still that chirp, and holding it as
            # a new long refused the chirp's own +3.400 answer.
            inside = (watch.long_head is not None
                      and watch.long_head <= onset < watch.long_head+round(3.340*fs))
            # Rule 1: WS8EOC 15:41Z's unheard 23.512 long is a read
            # hypothesis, not a measured span barring the 24.437 request.
            # K4MSU 20:23Z: an older located head cannot locate this onset.
            if ((held is None or onset > held) and not inside
                    and (slot is not None and slot.max() > midpoint
                         or located is not None and abs(located[0]-onset) <= round(.035*fs))):
                watch.acquired_raster, watch.heard_on = (onset, round(self.timing.period(Kind.LONG)*fs)), onset
            # WS8EOC 12-09 48.50 s: our body covered a short's head and the
            # watch read that as a long, so the eleven v10 behind it were
            # only measured for energy. A head we keyed over says nothing of
            # its form: the next slot is still read as a short.
            covered = told and slot is None and any(
                e.stream_sample < onset+round(.240*fs)
                and e.stream_sample+round(e.duration_s*fs) > onset for e in self.emissions)
            if watch.clock.next_due == onset and not covered:
                watch.clock.cycle_s = self.timing.period(Kind.LONG)
        elif held is None or onset >= held+round(3.340*fs):
            # Silence clears physical protection, retaining the answer grid.
            watch.acquired_raster, watch.heard_on = (watch.onset, round(self.timing.cycle_s*fs)), None
        if on or origin+len(audio) >= following+round(.060*fs):
            # An "off" is asked again until the whole cycle has been heard.
            watch.verdicts[onset] = on
        for old in [at for at in watch.verdicts if at < onset-6*fs]:
            del watch.verdicts[old]
        self.live_events.append(dict(row, runs_on=on, answer_candidates=watch.answer_candidates))
        return on

    @contextmanager
    def scoped_clock(self, clock, *, watch_generation=None):
        """A feed may replace/revoke the owner. Such a transition wins restoration."""
        primary = self.clock
        old_generation = self._watch_read_generation
        passive = (self.peer_watch is not None and self.peer_watch.passive
                   and watch_generation == self.peer_watch.generation)
        carrier = self.cfo_hz, self._word_cfo_hz, self._body_carrier_known
        self.clock = clock
        self._watch_read_generation = watch_generation
        try:
            yield
        finally:
            if self.clock is clock:
                self.clock = primary
                if passive:
                    # Rule 1 / K4MSU-80 12-12 04:44Z: packet search
                    # cannot retune the independent X27/V27 answer reader.
                    self.cfo_hz, self._word_cfo_hz, self._body_carrier_known = carrier
            self._watch_read_generation = old_generation

    def finish_peer_watch(self, watch, onset):
        # Account the nominal consumed slot, even when admission replaced phase.
        # Rule 1 / K4MSU-40 12-17: the ISS answer clock owns silence;
        # passive packet reads are not additional missed answer cycles.
        silent = self.silent_cycles if watch.passive else self.finish_cycle(onset)
        current = self.peer_watch
        if current is not None and abs(current.clock.next_due-onset) <= round(.035*self.fs):
            current.clock.next_due += round(current.clock.cycle_s*self.fs)
            if current.heard_on is not None:
                # Hearing, not a reader, held this slot long. The next is read afresh.
                current.clock.cycle_s = self.timing.cycle_s
        return silent

    def note_gap(self, begin, end):
        self.capture_gaps = [(a, b) for a, b in self.capture_gaps if b > end-6*self.fs]
        self.capture_gaps.append((begin, end))
        overlaps = False
        for cache, support_s in ((self._sf8_prepared, p4oracle.LONG_PREFIX_S),
                                (self._sf8_rf_references, p4oracle.LONG_PREFIX_S),
                                (self._sf8_cache, 3.280), (self._long_prepared, p4oracle.LONG_PREFIX_S),
                                (self._robust_long_cache, 3.355), (self._sf8_recoveries, 3.280),
                                (self._long_cache, 3.400)):
            for key in list(cache):
                support_end = key[0]+round(support_s*self.fs)
                if cache is self._robust_long_cache:
                    support_end = min(support_end, cache[key]['end'])
                if begin < support_end and end > key[0]-round(.100*self.fs):
                    del cache[key]
                    overlaps = True
        for key in list(self._long_jobs):
            support_end = self._long_jobs[key].get('support_end', key[0]+round(3.4*self.fs))
            if begin < support_end and end > key[0]-round(.1*self.fs):
                del self._long_jobs[key]
        # Reply-carrier gaps after the complete body do not erase repeat
        # evidence. Only a gap through the observation/filter support does.
        def affected(onset):
            return begin < onset+round(3.300*self.fs) and end > onset-round(.100*self.fs)

        self._remembered_longs = {key: row for key, row in self._remembered_longs.items()
                                  if not affected(row[3])}
        for copies in self._long_copies.values():
            copies.forget(affected)
        self._long_inputs = {key: row for key, row in self._long_inputs.items()
                             if not (begin < row['end'] and end > row['origin'])}
        if (overlaps or self.clock is not None and self.clock.expects == Expect.PACKET
                and begin < self.clock.next_due+round(3.306*self.fs)
                and end > self.clock.next_due-round(.100*self.fs)):
            self._long_hint = None

    def invalidate_long_phase(self):
        self._long_generation += 1
        self._long_hint = None
        self._sf8_prepared.clear()
        self._sf8_rf_references.clear()
        self._sf8_cache.clear()
        self._sf8_heard.clear()
        self._long_prepared.clear()
        self._long_heads.clear()
        self._robust_long_cache.clear()
        self._long_cache.clear()
        self._long_jobs.clear()
        self._remembered_longs.clear()
        self._long_inputs.clear()
        self._sf8_recoveries.clear()

    def set_receive_phase(self, phase):
        if phase != self._long_phase:
            self.invalidate_long_phase()
        self._long_phase = phase

    def _prune_long_preparation(self, predicted):
        for cache in (self._sf8_prepared, self._sf8_rf_references, self._sf8_cache,
                      self._long_prepared, self._long_heads, self._sf8_recoveries):
            for key in list(cache):
                if key[0] < predicted-6*self.fs:
                    del cache[key]

    @property
    def probe_reserve_s(self):
        """What the robust and chirp probes of a partial packet read have
        cost lately, or None before any has run."""
        return max(self.probe_costs) if self.probe_costs else None

    def sf8_prepared(self):
        if self.clock is None or not self._sf8_allowed():
            return False
        entry = self._sf8_prepared.get((self.clock.next_due, self.clock.cfo_hz))
        return (entry is not None and not isinstance(entry, PreparationFailure)
                and entry.coherence >= .40)

    def _sf8_first(self):
        """Whether a placed SF8 prefix is read before the SF16 finish.

        SF8 work closes 10 ms before SF16's, so behind the SF16 finish it
        expires. SF8 placement alone does not rank the forms: K4SPB 1114 had
        SF8 frames at .32 and .39 and SF16 copies placing SF8 at .22-.42. The
        SF16 prefix does across the six recorded LONG arms: .08-.14 under
        every SF8 copy, .17 and up under every SF16 copy read.
        """
        key = (self.clock.next_due, self.clock.cfo_hz)
        placed = self._sf8_prepared.get(key)
        if placed is None or isinstance(placed, PreparationFailure):
            return False
        if placed.coherence >= .40:
            return True
        prefix = self._long_prepared.get(key)
        if prefix is None:
            return False
        if 'coherence' not in prefix:
            prefix['coherence'] = p4oracle.long_prefix_coherence(prefix)
        return prefix['coherence'] < .16

    def prefer_sf16(self):
        head = self._long_head()
        return head is not None and 'spread' in head

    def prepared_long(self):
        key = self.clock.next_due, self.clock.cfo_hz
        prefix = self._long_prepared.get(key)
        if prefix is not None and p4oracle.long_prefix_coherence(prefix) >= .16:
            return 'sf16'
        if self.sf8_prepared() or self._sf8_first():
            return 'sf8'
        if self.has_normal_long(self.clock.next_due):
            return 'normal'
        return None

    def has_normal_long(self, onset):
        return any(v.get('kind') == 'normal' and v.get('obs') is not None
                   and abs(k[0]-onset) < self.fs//20
                   for k, v in self._long_cache.items())

    def pending_long_support(self, onset):
        """Extra input needed by an unread, unresolved SF16 field domain."""
        return onset+round(3.330*self.fs) if any(
            row['obs'] is None and row.get('count', 369) == 369
            and abs(key[0]-onset) < self.fs//20
            for key, row in self._robust_long_cache.items()) else None

    def _sf8_allowed(self):
        return self.clock is not None

    def _long_form(self, audio, origin):
        """'normal' or 'sf16' where this slot's header names it, else None. A
        repeat's header names no level: it goes by the last packet named or
        read, which orders the preparations and rules nothing out."""
        predicted, cfo, fs = self.clock.next_due, self.clock.cfo_hz, self.fs
        if any(row.get('kind') == 'normal' and self._settled(row)
               and abs(at-predicted) < fs//20 for (at, _), row in self._long_cache.items()):
            return 'normal'
        header = p4robustrx.find_header(p4oracle.long_head_steps(
            audio, fs, (predicted-origin)/fs, cfo))
        if not header.clear:
            return None
        if header.name != 'RQ':
            self._long_named = predicted, 'sf8' if header.name == 4 else 'sf16'
        at, named = self._long_named or (0, None)
        recent = 0 <= predicted-at < round((p4combine.MAX_MISSED+1.5)*self.timing.period(Kind.LONG)*fs)
        return 'sf16' if recent and named == 'sf16' else None

    def _recover_sf8(self, *a, **kw):
        key = (self.clock.next_due, self.clock.cfo_hz)
        self._prune_long_preparation(key[0])
        self._sf8_recoveries[key] = self._sf8_recoveries.get(key, 0)+1
        return p4rx.recover_robust(*a, **kw)

    def _place_sf8(self, z, cfo, count, prefix=None):
        observed = self._recover_sf8(z, reference_start=8000, spread_factor=8,
            data_symbols=count, timing_offsets=range(-96, 97), cfo_hz=(cfo,), sf8_prefix=prefix)
        return p4sf8rx.settle(observed, 8000)

    def _preparation_status(self, format, result, reason, at, **fields):
        self.live_events.append(dict(event=f'{format} prepare', at=at,
            result=result, reason=reason, format_hint=self._long_hint,
            generation=self._long_generation, **fields))

    def _gaps(self, audio, origin):
        return [(max(0, a-origin), min(len(audio), b-origin)) for a, b in self.capture_gaps
                if a < origin+len(audio) and b > origin]

    def _bursts(self, audio, origin, **kwargs):
        return p4oracle.bursts(audio, self.fs, gaps=self._gaps(audio, origin), **kwargs)

    def note_held_word(self, em):
        # We are deaf under it; the peer's raster and our turn are unchanged.
        self.emissions.append(em)
        self._emission_revision += 1

    def note_refusal(self, kind, stream_sample):
        # No emitted waveform: the peer's raster is unchanged.
        pass

    def read_opening(self, audio, origin, onset):
        """Only a checked robust short spends the standing P4 grant."""
        self.expect_peer_packets(onset)
        for reg in self.read_partial(audio, origin, deadline=origin + len(audio)):
            obs = reg.observation
            if (obs.kind == Kind.SHORT and obs.value is not None
                    and not (obs.provisional or obs.weak or obs.unexpected)):
                return reg
        self.new_call()
        return None

    def expect_peer_packets(self, onset, *, cfo_hz=0.):
        """The clock a peer's first packet at `onset` would start, ahead of it."""
        self.clock = Clock(Expect.PACKET, onset, self._packet_after_word(), self.timing.cycle_s, cfo_hz)
        self.expected = True

    def new_cycle(self, at=None):
        self.consumed = None
        if self.clock:
            # The active packet watch owns this opportunity; its associated
            # word clock is an extra read, not an extra peer cycle.
            account = not (self.peer_watch is not None and not self.peer_watch.passive
                           and self.clock.expects == Expect.WORD)
            cycle = round(self.clock.cycle_s*self.fs)
            until = self.clock.next_due+cycle if at is None else at
            while self.clock.next_due < until:
                if (account and (self._counted_cycle is None
                        or self.clock.next_due > self._counted_cycle+self.fs//10)):
                    self.finish_cycle(self.clock.next_due)
                self.clock.next_due += cycle

    def _classification(self, sample):
        return next(
            (
                o
                for o in self.observations
                if o.kind != Kind.BODY and abs(o.stream_sample - sample) < self.fs // 10
            ),
            None,
        )

    def _answered_response(self, reg, generation):
        """Resolve an acted-on provisional head across its actual next key."""
        emission = self.last_emission
        proof = self._answered_generations.get(reg.observation.stream_sample)
        return (emission is not None and proof == (generation, self._train_generation)
                and reg.replaced is not None and reg.replaced.provisional
                and reg.outcome in (Registered.CONFIRMED, Registered.CONTRADICTED,
                                    Registered.EXPIRED)
                and reg.answered == emission.stream_sample
                and self._answered.get(reg.observation.stream_sample) == reg.answered
                and any(current is reg.observation for current in self.observations))

    def register(self, obs):
        reg = self._register(obs)
        generation = self._watch_read_generation
        independent = generation is not None
        watched = generation is not None and obs.kind in (Kind.SHORT, Kind.NORMAL, Kind.LONG, Kind.CHIRP)
        previous_watch = reg.replaced.stream_sample if reg.replaced is not None else obs.stream_sample
        if not watched and obs.kind in (Kind.SHORT, Kind.NORMAL, Kind.LONG, Kind.CHIRP):
            generation = self._peer_watch_evidence.get(previous_watch)
            watched = generation is not None
        if (obs.kind == Kind.SHORT and obs.value is not None and not obs.provisional
                and not obs.weak and not obs.unexpected and reg.outcome != Registered.EXPIRED):
            self.invalidate_long_phase()
        if (not obs.provisional and obs.frame is not None
                and reg.outcome != Registered.EXPIRED):
            if obs.kind == Kind.LONG and obs.sf8:
                self._long_hint = 'sf8'
            elif (obs.kind == Kind.LONG
                  and (any(entry['obs'] is obs for entry in self._robust_long_cache.values())
                       or obs.speedlevel in ('2', '3')
                       and any(entry['obs'] is obs for entry in self._long_jobs.values()))):
                # Rows 7/35, WS8EOC 49.760: a retained frontend's
                # completed job still owns the phase and remembered codeword.
                self._long_hint = 'sf16'
            elif obs.kind == Kind.LONG and obs.speedlevel in (
                    'SL5-long', 'SL6-long', 'SL7-long', 'SL8-long', 'SL9-long', 'SL10-long'):
                self._long_hint = 'normal'
            elif obs.kind != Kind.WORD:
                self.invalidate_long_phase()
        if (self.close_lease is not None and reg.replaced is not None
                and reg.outcome in (Registered.CONTRADICTED, Registered.EXPIRED)
                and reg.replaced.stream_sample == self.close_lease.first_request):
            self.close_lease.first_request = None
        previous = reg.replaced.stream_sample if reg.replaced else obs.after if obs.kind == Kind.BODY else obs.stream_sample
        target = self._responds_to.get(previous)
        evidence = self._response_evidence.get(previous)
        # Ordinary confirmations can outlive the train they already answered.
        refined_span = (reg.replaced is not None and reg.observation.kind == Kind.WORD
                        and (reg.replaced.word_span_supported or reg.observation.word_span_supported)
                        and (reg.replaced.stream_sample != reg.observation.stream_sample
                             or reg.replaced.word_span_supported != reg.observation.word_span_supported))
        if (refined_span or previous not in self._responds_to or target is None
                and (obs.kind in (Kind.LONG, Kind.CHIRP)
                     or self._train_target(reg.observation) is not None)):
            target = self._response_target(reg.observation)
            lease = self._train_target(reg.observation)
            evidence = lease[1:] if lease and lease[0] == target else None
        elif evidence is None and obs.kind == Kind.WORD:
            lease = self._train_target(reg.observation)
            evidence = lease[1:] if lease and lease[0] == target else None
        elif (evidence is not None and (self.train_lease is None
                or evidence[0] != self.train_lease.generation)
                and not self._answered_response(reg, evidence[0])):
            target, evidence = None, None
        self._responds_to[reg.observation.stream_sample] = target
        self._response_evidence[reg.observation.stream_sample] = evidence
        reg = replace(reg, responds_to=target,
                      response_generation=evidence[0] if evidence else None,
                      response_slot=evidence[1] if evidence else None,
                      response_owner=self if evidence else None)
        if watched:
            self._peer_watch_evidence[reg.observation.stream_sample] = generation
            reg = replace(reg, peer_watch_generation=generation,
                          primary_packet_due=(self.clock.next_due if not independent
                              and self.clock is not None and self.clock.expects == Expect.PACKET
                              and abs(obs.stream_sample-self.clock.next_due) <= round(.035*self.fs)
                              else None))
            if independent:
                reg = replace(reg, responds_to=None, response_generation=None,
                              response_slot=None, response_owner=None)
                self._responds_to[reg.observation.stream_sample] = None
                self._response_evidence[reg.observation.stream_sample] = None
            if self.peer_watch is not None and self.peer_watch.passive:
                reg = replace(reg, peer_watch_generation=None)
                self._peer_watch_evidence.pop(reg.observation.stream_sample, None)
        if (self.train_lease is not None and reg.response_generation == self.train_lease.generation
                and reg.response_slot == 0 and reg.outcome in (Registered.NEW, Registered.CONFIRMED)
                and obs.kind == Kind.WORD and not obs.provisional and not obs.weak
                and not obs.unexpected and (obs.word in ('T27', 'W27', 'Z27')
                    or self.train_lease.words in (frozenset(('X27', 'Z27', 'Y27')),
                                                 frozenset(('X27', 'T27', 'Z27', 'Y27')))
                    and obs.word == 'X27')):
            # Rule 3 / N5TW 21:17Z: admitting T27 to the opening
            # preserves the same nine-slot lease as its X27 neighbour.
            self.train_lease.max_slot = (
                9 if self.train_lease.words in (frozenset(('X27', 'Z27', 'Y27')),
                                               frozenset(('X27', 'T27', 'Z27', 'Y27'))) else 8)
        if self.hold is not None:
            self._live(reg)
            if reg.outcome != Registered.DUPLICATE:
                self.hold.peer(reg.observation)
        if self.breakin and reg.outcome != Registered.DUPLICATE:
            self.registrations.append(reg)
        if (obs.kind == Kind.BODY and obs.frame is not None
                and reg.outcome not in (Registered.DUPLICATE, Registered.EXPIRED)):
            self.revoke_train()
        return reg

    def _register(self, obs):
        if obs.fs != self.fs:
            raise ValueError("observation sample rate differs from the session")
        old = self._classification(obs.stream_sample)
        answer = self._answered.get(old.stream_sample) if old else None
        same_v27 = (old is not None and old.kind == obs.kind == Kind.WORD
                    and old.word == obs.word == 'V27')
        if same_v27 and old.extent_s is not None and old.extent_s < .240:
            # A later noise floor cannot retract a measured short transmission.
            obs = replace(obs, extent_s=min(old.extent_s, obs.extent_s)
                          if obs.extent_s is not None else old.extent_s)
        if (same_v27 and obs.provisional and not old.provisional
                and obs.extent_s is not None and obs.extent_s < .240):
            obs = replace(old, extent_s=obs.extent_s)
        if obs.kind == Kind.BODY:
            if old is None or old.provisional or old.word != "Y27":
                return RegisteredObservation(obs, Registered.DUPLICATE)
            if any(
                o.kind == Kind.BODY
                and abs(o.stream_sample - old.stream_sample) < self.fs // 10
                for o in self.observations
            ):
                return RegisteredObservation(obs, Registered.DUPLICATE)
            obs = replace(
                obs,
                stream_sample=old.stream_sample,
                first_chip=old.stream_sample - obs.origin,
                after=old.stream_sample,
            )
            self.observations.append(obs)
            return RegisteredObservation(obs, Registered.ENRICHED)
        if old is None:
            self.observations.append(obs)
            if obs.kind in (Kind.WORD, Kind.SHORT):
                self.expected = True
            return RegisteredObservation(obs, Registered.NEW)
        outcome = Registered.DUPLICATE
        watch = self.peer_watch
        watched_long = (watch is not None and self._watch_read_generation == watch.generation
                and watch.clock.expects == Expect.PACKET
                and abs(obs.stream_sample-watch.clock.next_due) <= round(.035*self.fs))
        primary_long = (self.clock is not None and self.clock.expects == Expect.PACKET
                and self.clock.cycle_s == self.timing.period(Kind.LONG)
                and abs(obs.stream_sample-self.clock.next_due) <= round(.035*self.fs))
        if ((watched_long or primary_long)
                and obs.kind in (Kind.LONG, Kind.CHIRP) and obs.frame is not None
                and not obs.provisional and not obs.weak and not obs.unexpected
                and old.kind == Kind.SHORT and old.provisional and not old.placed
                and old.frame is None and old.header is None
                and old.value is None and old.word is None):
            # WS8EOC 12-17 51.012: a CRC-valid packet on the owned long
            # clock resolves an empty short guess on that same input, whether
            # the primary reader or an independent watch completed it.
            outcome = Registered.CONFIRMED
        elif (old.kind == obs.kind == Kind.LONG and old.provisional
                and obs.provisional and not old.placed and obs.placed):
            outcome = Registered.ENRICHED
        elif (old.kind == obs.kind and (obs.kind == Kind.NORMAL or
                not old.provisional and obs.kind in (Kind.LONG, Kind.CHIRP))
                and old.frame is None and obs.frame is not None):
            if obs.kind == Kind.NORMAL:
                obs = replace(obs, stream_sample=old.stream_sample,
                              first_chip=old.stream_sample-obs.origin)
            outcome = Registered.ENRICHED
        elif (old.kind == obs.kind == Kind.NORMAL and old.frame is None
              and not old.peer_raster_tail and obs.peer_raster_tail):
            obs = replace(obs, stream_sample=old.stream_sample,
                          first_chip=old.stream_sample-obs.origin)
            outcome = Registered.ENRICHED
        elif (old.kind == obs.kind == Kind.LONG and old.frame is not None
              and obs.frame is not None and old.frame != obs.frame):
            outcome = Registered.CONTRADICTED
            self.live_events.append(dict(event='long-repeat-contradicted', at=obs.stream_sample))
        elif (old.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                and old.frame is None and not _decoded_short(old)
                and obs.kind != old.kind and obs.frame is not None
                and not obs.provisional and not obs.weak and not obs.unexpected):
            # Rule 1: the checked frame owns its form and slot; an empty
            # robust-short watch still needs scoped evidence.
            outcome = Registered.CONTRADICTED
        elif old.provisional and (not obs.provisional
                or old.kind == Kind.NORMAL and obs.kind == Kind.CHIRP):
            # An acquired chirp head must extend the read before its payload CRC.
            agrees = old.kind == obs.kind and all(
                getattr(old, f) is None or getattr(old, f) == getattr(obs, f)
                for f in ("word", "header", "value")
            )
            outcome = Registered.CONFIRMED if agrees else Registered.CONTRADICTED
        elif (old.kind == obs.kind == Kind.WORD and old.word == obs.word
              and not obs.provisional
              and abs(old.cfo_hz-obs.cfo_hz) > p4words.SYMBOL_RATE/2):
            outcome = Registered.ENRICHED
        elif (old.kind == obs.kind == Kind.WORD and old.word == obs.word
              and not obs.provisional and not old.word_span_supported
              and obs.word_span_supported):
            outcome = Registered.ENRICHED
        elif (
            old.kind == obs.kind == Kind.WORD
            and not obs.provisional
            and old.word == obs.word
            and obs.extent_s is not None
            and (old.extent_s is None
                 or obs.word == 'Y27' and .50 < old.extent_s < obs.extent_s
                 or obs.word == 'V27' and obs.extent_s < .240
                 and obs.extent_s < old.extent_s)
        ):
            outcome = Registered.EXTENDED
        if outcome != Registered.DUPLICATE:
            if old.stream_sample in self._body_attempted:
                self._body_attempted.add(obs.stream_sample)
            self.observations[self.observations.index(old)] = obs
            if answer is not None:
                self._answered[obs.stream_sample] = answer
                proof = self._answered_generations.get(old.stream_sample)
                if proof is not None:
                    self._answered_generations[obs.stream_sample] = proof
            if (
                self.pending_body
                and abs(self.pending_body.stream_sample - old.stream_sample)
                < self.fs // 10
            ):
                self.pending_body = obs if obs.word == "Y27" else None
            return RegisteredObservation(obs, outcome, old, answer)
        return RegisteredObservation(obs, outcome)

    def _off_lock(self, obs):
        """A word whose carrier sits away from the locked peer cannot move the lock.

        Peer words on the 11-14..11-17 tapes sit within 3.7 Hz of the peer's
        packets. K4MSU 1116 137.855-171.602: the gateway's own V27s, read one
        symbol rate low, took the lock, and every later scan centred there."""
        if obs.kind != Kind.WORD or not self._body_carrier_known or self.cfo_hz is None:
            return False
        carrier = obs.cfo_hz - p4words.CARRIER_HZ.get(obs.word, 0.)
        return abs(carrier - self.cfo_hz) > PEER_WORD_CFO_HZ

    def _on_lock(self, obs, audio, origin, whole, work=None):
        """A word scores as well one symbol rate (112.5 Hz) off its carrier as on
        it: K4MSU 1116 137.855 read 0.95 at -113 Hz and 0.93 on the gateway's
        carrier, where it despreads with more energy. Once the peer's carrier
        is known, a word read more than half a symbol rate off it is read again
        there, and that read stands whenever it names the same word."""
        if (obs.kind != Kind.WORD or obs.word not in p4words.CARRIER_HZ
                or not self._body_carrier_known or self.cfo_hz is None
                or abs(obs.cfo_hz - p4words.CARRIER_HZ[obs.word] - self.cfo_hz)
                <= p4words.SYMBOL_RATE / 2):
            return obs
        whole = whole and not obs.provisional
        lock = p4oracle.word_at(audio, self.fs, origin, (obs.stream_sample - origin) / self.fs,
                                cfo_hz=self.cfo_hz, slack_s=.010, whole=whole,
                                provisional=obs.provisional,
                                expected_words=tuple(p4words.CARRIER_HZ),
                                gaps=self._gaps(audio, origin), work=work)
        if lock is None or lock.word != obs.word:
            return obs
        return replace(obs, cfo_hz=lock.cfo_hz, coherence=lock.coherence, score=lock.score,
                       weak=lock.weak, word_span_supported=(lock.word_span_supported if whole
                                                            else obs.word_span_supported))

    def _emit(self, obs, result, audio=None, origin=None, *, whole=False, work=None):
        # An envelope without short training cannot place an off-raster answer.
        if (obs.kind == Kind.NORMAL and obs.frame is None and not obs.placed
                and obs.lattice < p4short.NORMAL_ACQUIRE_KNEE and self.clock is not None
                and abs(obs.stream_sample-self.clock.next_due) > round(.035*self.fs)):
            return
        if (obs.kind == Kind.SHORT and self._early_short is not None
                and self._classification(obs.stream_sample) is self._early_short):
            # The complete early read already had these effects, and the
            # driver may since have moved the raster on its answer: a second
            # copy of the same short cannot undo that.
            return
        if audio is not None:
            obs = self._on_lock(obs, audio, origin, whole, work)
        off_lock = self._off_lock(obs)
        announcing_repeat = (obs.kind == Kind.SHORT and self._announced_short is not None
            and obs.value in (None, self._announced_short[0]) and self.clock is not None
            and self.clock.expects == Expect.PACKET)
        if (obs.kind in (Kind.SHORT, Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                and not obs.weak and not obs.unexpected
                and (obs.placed or obs.frame is not None or obs.lattice > 0)):
            self._protect_peer_packet(obs.stream_sample, obs.kind, checked=obs.frame is not None
                or obs.kind == Kind.SHORT and obs.placed and obs.header in ('A', 'B')
                and obs.value is not None and 0 <= obs.value < 64)
        if not off_lock and _decoded_short(obs) and not announcing_repeat:
            self._short_ends_long(obs.stream_sample)
        if off_lock:
            self.live_events.append(dict(event='off-lock word', at=obs.stream_sample,
                                         word=obs.word, cfo_hz=round(obs.cfo_hz, 2),
                                         lock_hz=round(self.cfo_hz, 2)))
        reg = self.register(obs)
        if reg.outcome != Registered.DUPLICATE:
            result.append(reg)
            self.consumed = self.consumed or obs
        if announcing_repeat:
            # Rows 4/35b/36, rule 1: VE3KPG-40 12-12 19:39Z,
            # K4MSU-80 12:52Z and WS8EOC-40 14:23Z retain U27
            # on the announced raster through intervening short copies.
            return
        if (not obs.provisional and not obs.weak and not obs.unexpected
                and (_decoded_short(obs) or obs.frame is not None)):
            self._announced_short = None
        if (obs.kind in (Kind.LONG, Kind.CHIRP) and obs.frame is not None
                and not obs.provisional and not obs.weak and not obs.unexpected and not off_lock
                and reg.outcome not in (Registered.DUPLICATE, Registered.EXPIRED)
                and self.clock is not None and self.last_emission is not None
                and self.last_emission.role == Role.IRS
                and self.last_emission.stream_sample <= obs.stream_sample+round((3.460 + 3*self.timing.path_s)*self.fs)
                and not any(o.stream_sample > obs.stream_sample+self.fs//10
                            and (_decoded_short(o) or o.frame is not None)
                            for o in self.observations)):
            # Rows 7/34/43, rule 1: K4MSU-80 12-17 279.054's checked
            # long owns the 3.750 raster even behind the 282.461 fallback.
            # No stock tape covers decoder lateness.
            answered = self.last_emission.stream_sample >= obs.stream_sample
            self.clock = replace(self.clock, expects=Expect.PACKET,
                next_due=obs.stream_sample+(round(self.timing.period(Kind.LONG)*self.fs) if answered else 0),
                cycle_s=self.timing.period(Kind.LONG), slack_s=.035)
        if obs.late_decode:
            return
        if obs.word == "Y27":
            self.pending_body = self._classification(obs.stream_sample)
            if self.hold is not None:
                for at in list(self._body_heads):
                    if abs(at-obs.stream_sample) < self.fs//10:
                        del self._body_heads[at]
                if obs.stream_sample not in self._body_attempted:
                    self._body_heads[obs.stream_sample] = self.pending_body
        if obs.kind == Kind.NORMAL and obs.frame is None:
            if self.clock and abs(obs.stream_sample-self.clock.next_due) < self.fs//10:
                self.clock.misses = 0
                if not off_lock and self.clock.cycle_s == self.timing.period(Kind.LONG) and self.normal_short_timing(obs):
                    # ISSWAIT / VE3KPG-40 12-18: full short-layout training
                    # and its header move an inherited long raster to the
                    # short one without a body CRC. An established short
                    # raster keeps its phase (K4MSU-40 10-01 15:45Z, 39.744).
                    # This receive clock grants no turn or source credit.
                    self._protect_peer_packet(obs.stream_sample, obs.kind, checked=True)
                    self.clock.next_due = obs.stream_sample
                    self.clock.cycle_s = self.timing.cycle_s
            return
        if off_lock:
            # An alias or another station's word: registered, but never the lock.
            return
        if (not obs.provisional or self.breakin and obs.word == "Y27"
                or self.hold is not None and obs.kind == Kind.WORD
                and not (obs.word is None and self._word_horizon(obs) == .300)
                and not obs.weak):
            if obs.kind == Kind.WORD:
                self._word_cfo_hz = obs.cfo_hz
                if obs.word in p4words.CARRIER_HZ:
                    self.cfo_hz = obs.cfo_hz-p4words.CARRIER_HZ[obs.word]
                    self._body_carrier_known = True
                elif not self._body_carrier_known:
                    self.cfo_hz = obs.cfo_hz
            else:
                self.cfo_hz = obs.cfo_hz
                self._body_carrier_known |= obs.kind in (Kind.BODY, Kind.NORMAL)
            if self.clock is None and obs.kind != Kind.BODY:
                cycle = self.timing.period(obs.kind)
                self.clock = Clock(
                    Expect.WORD if obs.kind == Kind.WORD else Expect.PACKET,
                    obs.stream_sample,
                    self.timing.peer_key(Kind.SHORT) - .002 if obs.kind == Kind.WORD else self._packet_after_word(),
                    cycle,
                    self.cfo_hz,
                )
            if self.clock:
                self.clock.cfo_hz = self.cfo_hz
                self.clock.misses = 0
                # An unchecked long read near the raster leaves it standing:
                # K4MSU-40 12-12 19:03Z placed one 20 ms late at 103.527 and
                # every answer after it on that placement ran into the
                # gateway's next long (110.702 ... 121.952 refused).
                unchecked = (obs.kind in (Kind.LONG, Kind.CHIRP) and obs.frame is None
                             and abs(obs.stream_sample - self.clock.next_due) <= round(.035*self.fs))
                if (
                    obs.kind != Kind.BODY and not unchecked
                    and obs.stream_sample >= self.clock.next_due - self.fs // 10
                ):
                    self.clock.next_due = obs.stream_sample
                elif obs.kind == Kind.LONG and obs.stream_sample < self.clock.next_due:
                    cycle = round(self.timing.period(Kind.LONG)*self.fs)
                    self.clock.next_due = obs.stream_sample + max(
                        0, (self.clock.next_due-obs.stream_sample+cycle-1)//cycle)*cycle
                if obs.kind in (Kind.LONG, Kind.CHIRP):
                    self.clock.cycle_s = self.timing.period(Kind.LONG)
                elif (
                    obs.kind in (Kind.SHORT, Kind.NORMAL, Kind.BODY)
                    or obs.word == "Y27"
                ):
                    self.clock.cycle_s = self.timing.cycle_s
            if (obs.kind == Kind.SHORT and obs.value is not None and obs.value >= 48
                    and not obs.provisional and not obs.weak and not obs.unexpected
                    and obs.header in ('A', 'B') and self.clock is not None
                    and self.clock.expects == Expect.WORD
                    and reg.outcome in (Registered.NEW, Registered.ENRICHED, Registered.CONFIRMED)
                    and self.last_emission is not None and self.last_emission.role == Role.IRS
                    and self.last_emission.stream_sample <= obs.stream_sample+round((.960 + self.timing.path_s)*self.fs)):
                # Rows 4/36, rule 1: VE3KPG-80 12-17 53.516 v49/B owns
                # the packet raster even when read behind our fallback word.
                # No stock tape covers decoder lateness.
                answered = self.last_emission.stream_sample >= obs.stream_sample
                step = (self.timing.cycle_s + .006) if 52 <= obs.value < 56 else self.timing.cycle_s
                self.clock = replace(self.clock, expects=Expect.PACKET,
                    next_due=obs.stream_sample + (round(step*self.fs) if answered else 0),
                    cycle_s=self.timing.period(Kind.LONG) if answered else self.timing.cycle_s, slack_s=.035)

    @p4prepare.reader
    def read_breakin(self, audio, origin, *, carrier_end, work=None, words_only=False):
        self.breakin = True
        result = []
        cut = max(0, carrier_end - origin)
        for obs in p4oracle.word_tail(audio[cut:], self.fs, origin=origin + cut,
                                      refine=True, **({'work': work} if work else {})):
            if obs.word in (('X27', 'Y27') if words_only else ('Y27',)):
                if words_only and any(a < obs.stream_sample+round(.240*self.fs)
                                      and b > max(origin+cut, obs.stream_sample)
                                      for a, b in self.capture_gaps):
                    continue
                available = origin + len(audio) - obs.stream_sample
                if available < round(0.240 * self.fs):
                    obs = replace(obs, provisional=True,
                                  symbols_read=min(20, round(available * 112.5 / self.fs)))
                self._emit(obs, result, audio, origin, whole=True, work=work)
        if not words_only:
            result.extend(self.read_window(audio, origin, whole=True,
                                           **({'work': work} if work else {})))
        return result

    @p4prepare.reader
    def read_hold_word(self, audio, origin, *, due, carrier_end, work):
        """One P1 answer opportunity; no packet search behind a word head."""
        result = []
        self.breakin = True
        if len(audio) > round(.680*self.fs):
            lo = max(0, due-origin-round(.405*self.fs))
            audio = np.asarray(audio)[lo:lo+round(.680*self.fs)]
            origin += lo
        cut = max(0, carrier_end-origin)
        audio, origin = np.asarray(audio)[cut:], origin+cut
        if not len(audio) or not np.any(audio):
            return result
        # P1 tones need no wide word-bank search. Nominate SF16 coherence on
        # coarse carriers first; half-symbol-rate spacing preserves offset
        # words while using the existing robust despreading threshold.
        if not work.admits('head'):
            return result
        for offset in (0., -56.25, 56.25, -112.5, 112.5):
            if not work.checkpoint('head', reserve_s=.003):
                return result
            fraction, _, _ = p4oracle.placed_despread(audio, self.fs,
                max(0., (due-origin)/self.fs), (self.cfo_hz or 0.)+offset,
                count=12, slack_s=.130)
            if fraction >= p4oracle.ROBUST_FRACTION_KNEE:
                break
        else:
            return result
        if len(audio) >= round(.275*self.fs):
            for obs in p4oracle.word_scan(audio, self.fs, self.cfo_hz,
                    origin=origin, gaps=self._gaps(audio, origin), work=work):
                intact = not any(a < obs.stream_sample+round(.240*self.fs)
                                 and b > obs.stream_sample for a, b in self.capture_gaps)
                if obs.word in ('X27', 'Y27') and intact:
                    self._emit(obs, result, audio, origin, work=work)
            if result or (not cut and not work.deferred
                          and origin+len(audio) >= due+round(.275*self.fs)):
                return result
        obs = p4oracle.word_at(audio, self.fs, origin, (due-origin)/self.fs,
            cfo_hz=self.cfo_hz or 0., slack_s=.130, provisional=True,
            reacquire=True, work=work)
        if obs is not None and obs.word in ('X27', 'Y27') and not obs.weak:
            intact = not any(a < obs.stream_sample+round(20/112.5*self.fs)
                             and b > max(origin, obs.stream_sample)
                             for a, b in self.capture_gaps)
            if intact:
                self._emit(obs, result, audio, origin, work=work)
                if (origin+len(audio) >= obs.stream_sample+round(.240*self.fs)
                        and work.admits('refine')):
                    result.extend(self.read_breakin(audio, origin, carrier_end=origin,
                                                    work=work, words_only=True))
            return result
        if work.deferred:
            return result
        fraction, _, _ = p4oracle.placed_despread(audio, self.fs,
            max(0., (due-origin)/self.fs), self.cfo_hz or 0., count=12, slack_s=.130)
        if fraction < p4oracle.ROBUST_FRACTION_KNEE:
            return result
        if not work.admits('refine'):
            return result
        return self.read_breakin(audio, origin, carrier_end=origin,
                                  work=work, words_only=True)

    def expire_hold_words(self, onsets):
        for obs in list(self.observations):
            if (not obs.provisional or obs.word not in ('X27', 'Y27')
                    or obs.stream_sample not in onsets):
                continue
            self.observations.remove(obs)
            self._body_heads.pop(obs.stream_sample, None)
            if self.pending_body == obs:
                self.pending_body = None
            reg = RegisteredObservation(obs, Registered.EXPIRED,
                obs, self._answered.get(obs.stream_sample),
                self._responds_to.get(obs.stream_sample))
            self.registrations.append(reg)
            self._live(reg)

    def _word(self, audio, origin, *, provisional=False, whole=False):
        onset = (self.clock.next_due-origin)/self.fs
        words = self._placed_words()
        if (self.peer_watch is not None and self.peer_watch.passive
                and self._watch_read_generation == self.peer_watch.generation):
            # Rule 1 / K4MSU-40 12-17: this watch reads packets;
            # Y27 can lead a body, while ACK words belong to the ISS clock.
            words = {'Y27'}
        slack = self.clock.slack_s
        if slack > WORD_SLACK_S and (self.clock.expects == Expect.WORD or self.timing.path_s):
            # Propagation extends the late side, not the preceding packet's tail.
            onset += (slack - WORD_SLACK_S) / 2
            slack = (slack + WORD_SLACK_S) / 2
        cfo = self.clock.cfo_hz
        offsets = None
        if self._word_cfo_hz is not None:
            # Z27 has no measured body offset; preserve its legacy word reference.
            offsets = dict(p4words.CARRIER_HZ) if self._body_carrier_known else {}
            for name in p4words.BANK.keys()-p4words.CARRIER_HZ.keys():
                offsets[name] = self._word_cfo_hz-cfo
        # An unnamed head has only an absolute carrier, not a body reference.
        for head in reversed(self.observations):
            if (head.word is None and head.kind == Kind.WORD and head.provisional
                    and not head.weak and self._word_horizon(head) == .300
                    and abs(head.stream_sample-self.clock.next_due) <= round(slack*self.fs)):
                cfo = head.cfo_hz
                offsets = {}
                break
        obs = p4oracle.word_at(audio, self.fs, origin, onset,
            cfo_hz=cfo, slack_s=slack, provisional=provisional, whole=whole,
            expected_words=words, diagnostics=self.live_events, gaps=self._gaps(audio, origin),
            carrier_offsets=offsets, reacquire=True)
        if obs is None and provisional and self.hold is not None and self.cfo_hz is None:
            obs = p4oracle.word_at(audio, self.fs, origin, onset,
                cfo_hz=None, slack_s=slack, provisional=True, whole=whole, expected_words=words,
                diagnostics=self.live_events, gaps=self._gaps(audio, origin))
        if (obs is None and self.hold is not None and self.cfo_hz is None
                and p4oracle.placed_despread(audio, self.fs, onset, 0., count=20)[0]
                >= p4oracle.ROBUST_FRACTION_KNEE):
            for candidate in p4oracle.word_tail(audio, self.fs, origin=origin, refine=True):
                if abs(candidate.stream_sample-self.clock.next_due) > round(slack*self.fs):
                    continue
                obs = p4oracle.word_at(audio, self.fs, origin, onset,
                    cfo_hz=candidate.cfo_hz-p4words.CARRIER_HZ.get(candidate.word, 0.), slack_s=slack, provisional=provisional, whole=whole,
                    expected_words=words, diagnostics=self.live_events, gaps=self._gaps(audio, origin))
                if obs is not None:
                    break
        return self._ladder_word(obs, origin + len(audio))

    @p4prepare.reader
    def read_turn_word(self, audio, origin, *, body_only=False, preview=False):
        """The IRS can hear a held V27 at word + .935 instead of a packet at + .330."""
        em = self.last_emission
        if (self.clock is None or self.clock.expects != Expect.PACKET
                or (self.clock.cycle_s != self.timing.cycle_s and self._announced_short is None and not body_only)
                or em is None
                or (em.kind != Kind.WORD and not self._close_grant_word)
                or em.role != Role.IRS):
            return None if preview else []
        cycle = round(self.timing.cycle_s*self.fs)
        at = em.stream_sample + round(self.timing.theirs(Kind.SHORT)*self.fs)
        at += max(0, round((self.clock.next_due-at)/cycle))*cycle
        long_wait = self.clock.cycle_s == self.timing.period(Kind.LONG)
        last = origin+len(audio)-round(.240*self.fs) if long_wait else at
        obs = None
        while at <= last:
            if long_wait and self.short_ready(at - round(
                    (self.timing.theirs(Kind.SHORT) - self.timing.after_our_word(Kind.SHORT))*self.fs)):
                at += cycle
                continue
            args = (audio, self.fs, origin, (at-origin)/self.fs + self.timing.path_s/2)
            kwargs = dict(slack_s=.035 + self.timing.path_s/2, expected_words=self.expected_words,
                          gaps=self._gaps(audio, origin))
            if preview:
                head = p4oracle.word_at(*args, **kwargs, cfo_hz=self.clock.cfo_hz, provisional=True)
                if head and not head.weak and not head.unexpected and head.word in ('V27', 'Y27'):
                    return head
                return None
            obs = p4oracle.word_at(*args, **kwargs,
                cfo_hz=self.clock.cfo_hz, whole=True, diagnostics=self.live_events)
            if obs is None:
                head = p4oracle.word_at(*args, **kwargs, cfo_hz=None, provisional=True)
                if head is not None and head.word == 'V27':
                    obs = p4oracle.word_at(*args, **kwargs,
                        cfo_hz=head.cfo_hz, whole=True, diagnostics=self.live_events)
            if obs is not None:
                break
            at += cycle
        result = []
        if (obs is not None and (obs.word == 'V27' and not body_only
                # Rules 1/6 / W05 05:24Z: Y27 at 6,795,085 is a
                # new body on this answer phase, not another unread slot.
                or obs.word == 'Y27' and not self._close_grant_word) and not obs.provisional
                and not obs.weak and not obs.unexpected
                and (obs.word == 'Y27' or obs.extent_s is None or obs.extent_s <= .50)):
            packet_due = self.clock.next_due
            self._emit(obs, result, audio, origin, whole=True)
            if self._close_grant_word:
                # The grant's word answer is evidence beside its packet raster.
                self.clock.next_due = packet_due
            else:
                self.clock.expects = Expect.WORD
                self.clock.cycle_s = self.timing.cycle_s
                if long_wait and obs.word == 'V27':
                    self.clock.next_due = obs.stream_sample+cycle
        return result

    @p4prepare.reader
    def read_repeat_answer(self, audio, origin):
        """KO4HJO 1117 30.358: the gateway answered our opening repeat word with
        V27 at word + RESPONSE_S each cycle, off the Y27 raster our clock holds."""
        em = self.last_emission
        if self.clock is None or em is None or em.kind != Kind.WORD or em.role != Role.IRS:
            return []
        cycle = round(self.timing.cycle_s*self.fs)
        first = em.stream_sample + round(self.timing.theirs(Kind.SHORT)*self.fs)
        result = []
        last = first + (origin + len(audio) - round(.300*self.fs) - first)//cycle*cycle
        # Row 46 / W00 00:48Z: a long receive horizon can contain three
        # short receiver words; retaining only the last loses the V27 run.
        begin = last - (2*cycle if self.clock.cycle_s == self.timing.period(Kind.LONG) else 0)
        for at in range(begin, last+1, cycle):
            if at < origin or any(not o.provisional and abs(o.stream_sample-at) < self.fs//10
                                  for o in self.observations):
                continue
            obs = p4oracle.word_at(audio, self.fs, origin, (at-origin)/self.fs + self.timing.path_s/2,
                slack_s=.035 + self.timing.path_s/2, expected_words=self.expected_words,
                gaps=self._gaps(audio, origin),
                whole=True, diagnostics=self.live_events, cfo_hz=self.clock.cfo_hz)
            if (obs is not None and obs.word == 'V27' and not obs.provisional
                    and not obs.weak and not obs.unexpected):
                due, expects = self.clock.next_due, self.clock.expects
                self._emit(obs, result)
                # The Y27 raster still owns the unread body's repeat.
                self.clock.next_due, self.clock.expects = due, expects
        return result

    @p4prepare.reader
    def read_repeat_short(self, audio, origin, *, onset=None, tracked=False, field_only=False):
        # Rows 4/35b/36, rule 1: 12-12 VE3KPG/K4MSU/WS8EOC announcing
        # copies retain the long raster; a provisional long cannot hide a copy.
        clock, fs = self.clock, self.fs
        if clock is None or clock.expects != Expect.PACKET:
            return []
        inside = onset is not None
        onset = clock.next_due if onset is None else onset
        cycle = round(self.timing.cycle_s*fs)
        prior = next((o for o in reversed(self.observations)
                      if o.kind == Kind.SHORT and not o.provisional and o.value is not None
                      and (abs(clock.next_due - o.stream_sample - cycle) < fs//10
                           or self._announced_short is not None
                           and o.value == self._announced_short[0]
                           and o.stream_sample < onset)), None)
        if prior is None or any((o.kind == Kind.SHORT and not o.provisional or o.frame is not None)
                                and abs(o.stream_sample - onset) < fs//10
                                for o in self.observations):
            return []
        if tracked:
            if not _decoded_short(prior):
                return []
            field = p4oracle.tracked_short(audio, fs, onset-origin, clock.cfo_hz, prior.value)
            if field is None:
                return []
        else:
            field = p4oracle.robust_at(audio, fs, (onset - origin)/fs, clock.cfo_hz)
        knee = (p4oracle.coherence_knee(field['p4_walsh_peak'], p4oracle.ROBUST_FRACTION_KNEE)
                if inside else p4oracle.FULL_PEAK_COHERENCE)
        # Row 4/rule 1: only a whole short read can clear the awaited long;
        # a Walsh value without its header may belong to that long's body.
        if (field['first_chip'] is None or field['p4_value'] is None
                or inside and field['p4_hdr'] not in ('A', 'B')
                or not inside and field['p4_value'] != prior.value
                or field['p4_walsh_peak'] < p4oracle.ROBUST_BLOCK_KNEE
                or field['coherence'] < knee):
            if inside and not field_only and self._announced_short is not None:
                temporary = replace(clock, next_due=onset)
                with self.scoped_clock(temporary):
                    packet = self._packet(audio, origin, partial=True)
                if packet is not None and packet.kind in (Kind.LONG, Kind.CHIRP):
                    # Row 4/rule 1: WS8EOC-80 12-13 01:10Z starts
                    # its SL3 at 43.511 after intervening v60 copies;
                    # the real receive span still excludes a held answer.
                    self.clock = replace(clock, next_due=packet.stream_sample, cycle_s=self.timing.period(Kind.LONG))
                    result = []
                    self._emit(packet, result)
                    return result
            return []
        header = field['p4_hdr'] if field['p4_hdr'] in ('A', 'B') else 'B'
        first = field['first_chip']
        result = []
        obs = Observation(
            Kind.SHORT, fs, origin, first, origin+first,
            p4robusttx.SHORT_SYMBOLS/112.5, clock.cfo_hz, field['coherence'],
            header=header, value=field['p4_value'], walsh_peak=field['p4_walsh_peak'],
            placed=True, form='robust-short')
        if tracked and not inside:
            self._early_short = obs
        self._emit(obs, result)
        return result

    def _rung_slot_short(self, audio, origin, result):
        """A robust short in the answer slot of a packet we keyed, where a word
        was due (K4MSU-80 12-12 04:44Z: v37/A at 151.607 behind our v60, then
        v37/B every 1.25 s). Its header, read by +0.20 s, keeps our next rung
        out of it; the whole short is read in time for its 0.925 s answer."""
        clock, em, fs = self.clock, self.last_emission, self.fs
        if (clock is None or clock.expects != Expect.WORD or em is None
                or em.role != Role.ISS or em.kind == Kind.WORD):
            return
        at, end = self._packet_prediction(audio, origin), origin + len(audio)
        held = [o for o in self.observations
                if o.kind == Kind.SHORT and abs(o.stream_sample - at) < fs // 10]
        if any(not o.provisional for o in held) or end < at + round(.20 * fs):
            return
        onset_s, cfo = (at - origin) / fs, clock.cfo_hz
        if end >= at + round(.80 * fs):
            field = p4oracle.robust_at(audio, fs, onset_s, cfo)
            if (field['first_chip'] is None or field['p4_value'] is None
                    or field['p4_walsh_peak'] < p4oracle.ROBUST_BLOCK_KNEE
                    or field['coherence'] < p4oracle.FULL_PEAK_COHERENCE):
                return
            first, coherence = field['first_chip'], field['coherence']
            header = field['p4_hdr'] if field['p4_hdr'] in ('A', 'B') else None
            value, peak, provisional = field['p4_value'], field['p4_walsh_peak'], False
        elif held:
            return
        else:
            head = p4oracle.robust_head_at(audio, fs, onset_s, cfo)
            if head is None:
                return
            header, coherence, first = head
            value, peak, provisional = None, None, True
        self._emit(Observation(
            Kind.SHORT, fs, origin, first, origin + first,
            p4robusttx.SHORT_SYMBOLS / 112.5, cfo, coherence, provisional=provisional,
            header=header, value=value, walsh_peak=peak, placed=True,
            form='robust-short'), result)

    def _ladder_word(self, obs, end):
        if obs is not None and self._word_horizon(obs) == .300:
            if end < obs.stream_sample + round(.300 * self.fs):
                return replace(obs, word=None, provisional=True, unexpected=False)
        return obs

    def _word_horizon(self, obs):
        target = self._response_target(obs)
        if (obs.word in (None, 'BREAKIN', 'Y27')
                and any(e.stream_sample == target and e.role == Role.ISS and e.kind == Kind.SHORT
                        for e in self.emissions)):
            return .300
        return WORD_HORIZON_S

    def _packet_prediction(self, audio, origin):
        """A late edge can place the short reader before we have a peer raster."""
        due = self.clock.next_due
        if self.timing.path_s and self.clock.slack_s > WORD_SLACK_S:
            begin = max(0, due-origin-round(.15*self.fs))
            for start, _ in self._bursts(audio[begin:], origin+begin, bridge_s=.035):
                at = origin + begin + round(start*self.fs)
                if self.timing.in_window(at-due, self.fs):
                    if at-due > round(WORD_SLACK_S*self.fs):
                        return at
                    break
        return due

    def _reply_carrier(self, audio, origin):
        if self.last_emission is None or not self.last_emission.packet_reply:
            return False
        begin = max(0, self.clock.next_due-round(.15*self.fs)-origin)
        if begin >= len(audio):
            return False
        for start, duration in self._bursts(audio[begin:], origin+begin, bridge_s=.035):
            at = origin+begin+round(start*self.fs)
            # A late word still needs its first twenty symbols before
            # its carrier can be taken for a packet.
            if (self.timing.in_window(at-self.clock.next_due, self.fs, .05)
                    and (at <= self.clock.next_due+round(.05*self.fs) or duration >= 20/112.5)
                    and at+round(duration*self.fs) >= self.clock.next_due+round(.10*self.fs)):
                return True
        # A filled window can hide the energy edge. A coherent normal header
        # also reserves the packet window, without accepting any source bytes.
        return self._reply_header(audio, origin)

    def _reply_header(self, audio, origin):
        begin = max(0, self.clock.next_due-round(.15*self.fs)-origin)
        if begin >= len(audio):
            return False
        z = p4rx.audio_to_baseband(np.asarray(audio)[begin:], self.fs)
        nominal = round((self.clock.next_due-origin-begin)*28800/self.fs)+p4short.GEOM
        positions = nominal+128+16*(np.arange(p4shorttx.HEADER_CHIPS)-p4shorttx.HEADER_CHIPS)
        indices = p4short.WIDE[:, None]+positions
        indices = indices[(indices[:, 0] >= 0) & (indices[:, -1] < len(z))]
        if not len(indices):
            return False
        matched = p4rx.matched_filter(z*np.exp(-2j*np.pi*self.clock.cfo_hz*np.arange(len(z))/28800))
        chips = matched[indices]
        energy = np.sqrt(np.sum(abs(chips)**2, axis=1)*p4shorttx.HEADER_CHIPS)
        scores = abs(chips @ np.array([p4shorttx.HEADER, p4shorttx.HEADER_B]).conj().T)
        return bool(np.max(scores/np.maximum(energy[:, None], 1e-30)) >= .35)

    def _grant_take(self, audio, origin, result):
        em = self.last_emission
        if (em is None or not em.packet_reply or em.role != Role.ISS
                or self.peer_onset is None or self.clock is None
                or self.clock.expects != Expect.WORD):
            return
        cycle = round(self.timing.cycle_s*self.fs)
        at = self.peer_onset + ((em.stream_sample-self.peer_onset)//cycle+1)*cycle
        if any(o.kind == Kind.NORMAL and o.peer_raster_tail
               and abs(o.stream_sample-at) < self.fs//10 for o in self.observations):
            return
        end = at+round(.805*self.fs)
        carrier_end = em.stream_sample+round(em.duration_s*self.fs)
        latest_end = end+round(.030*self.fs)
        if origin+len(audio) < latest_end:
            return
        cut = max(0, carrier_end-origin)
        frame = round(p4oracle.rxfront.OCCUPANCY_FRAME_S*self.fs)
        # Place a frame edge on the last permitted tail sample. Read past it
        # when available so an active run cannot borrow the capture boundary
        # as its end.
        shift = (latest_end-origin-cut) % frame
        start = cut+shift
        scan_end = min(len(audio), latest_end+2*frame-origin)
        if start >= scan_end:
            return
        # A delayed burst leaves quiet at the opening. A continuous burst
        # leaves quiet after its observed end. Both floors come from audio.
        scan_levels, _ = p4oracle._frames(audio[start:scan_end], self.fs)
        if len(scan_levels) < 8:
            return
        opening = scan_levels[:8]
        peak = float(np.percentile(scan_levels, 90))
        first = float(np.median(opening[:4]))
        if first < peak-20:
            floor = first
        elif scan_levels[-1] < peak-20:
            floor = float(scan_levels[-1])
        else:
            return
        for burst_start_s, duration in self._bursts(audio[start:scan_end], origin+start,
                                                    bridge_s=.035, knee_db=20,
                                                    floor_db=floor):
            burst_start = origin+start+round(burst_start_s*self.fs)
            burst_end = burst_start+round(duration*self.fs)
            # _bursts closes an active run at its input boundary too. Only a
            # following, measured quiet frame proves this is a burst end.
            end_frame = round((burst_end-origin-start)/frame)
            if (end_frame >= len(scan_levels)
                    or scan_levels[end_frame] > floor+20):
                continue
            if (burst_start <= carrier_end+shift
                    and abs(burst_end-end) <= round(.030*self.fs)):
                obs = Observation(Kind.NORMAL, self.fs, origin, at-origin, at,
                                  .805, self.cfo_hz, 0., placed=True,
                                  peer_raster_tail=True, form='normal-short')
                self._emit(obs, result)
                self.clock = replace(self.clock, expects=Expect.PACKET,
                                     next_due=at+cycle, after_s=self._packet_after_word(),
                                     cycle_s=self.timing.cycle_s, slack_s=.035, misses=0)
                self._normal(audio, origin, predicted=at)
                return

    def restore_grant_clock(self, onset):
        """Resume the grant's word-slot decision before its next key deadline."""
        if self.clock is not None:
            self.invalidate_long_phase()
            self.clock = replace(self.clock, expects=Expect.WORD,
                                 next_due=onset, after_s=self.timing.theirs(Kind.SHORT),
                                 cycle_s=self.timing.cycle_s, slack_s=WORD_SLACK_S + self.timing.path_s, misses=0)

    @p4prepare.reader
    def read_request_head(self, audio, origin, *, deadline, announcing=False):
        result = []
        word = self._word(np.asarray(audio)[:max(0, deadline-origin)], origin,
                          provisional=True)
        if (word is not None and not word.weak
                and (word.word in (None, 'BREAKIN', 'Y27')
                     or announcing and word.word == 'U27')):
            self._emit(word, result)
        return result

    def short_ready(self, onset):
        obs = self._classification(onset)
        return (obs is not None and obs.kind == Kind.SHORT and _decoded_short(obs)
                and obs.walsh_peak is not None and obs.walsh_peak >= p4oracle.ROBUST_BLOCK_KNEE
                and obs.coherence >= p4oracle.coherence_knee(
                    obs.walsh_peak, p4oracle.ROBUST_FRACTION_KNEE))

    def _body_extent(self, audio, origin, head):
        first = head.stream_sample - origin
        extent = p4oracle._extent(audio, self.fs, first/self.fs, word='Y27',
                                  gaps=self._gaps(audio, origin))
        return replace(head, origin=origin, first_chip=first, extent_s=extent)

    @p4prepare.reader
    def prepare_body(self, audio, origin):
        head = self._word(audio, origin)
        if (head is not None and head.word == 'Y27' and _decoded_short(head)
                and abs(head.stream_sample-self.pending_body.stream_sample) < self.fs//100):
            return head

    @p4prepare.reader
    def prepare_packet(self, audio, origin):
        # The word bracket closes before the packet field. Only the head
        # correlation is final here. Extent and body still need the tail.
        word = self._word(audio, origin, provisional=True)
        if word is not None:
            return word, False
        onset = (self.clock.next_due-origin)/self.fs
        fraction = p4oracle.placed_despread(audio, self.fs, onset, self.clock.cfo_hz)[0]
        return None, fraction >= p4oracle.ROBUST_FRACTION_KNEE

    @p4prepare.reader
    def read_partial(self, audio, origin, *, deadline, packet_head=None, short_only=False,
                     normal_only=False, body_head=None, word_only=False):
        result = []
        if not (self.admitted or self.expected) or not self.clock:
            return result
        audio = np.asarray(audio)[: max(0, deadline - origin)]
        if body_head is not None:
            head = replace(body_head, origin=origin, first_chip=body_head.stream_sample-origin,
                           extent_s=None)
            self._emit(head, result, audio, origin, whole=True)
            at = head.stream_sample
            if (head.placed and at not in self._body_attempted and self.hold is not None
                    and origin+len(audio) >= at+round(.805*self.fs)):
                self.hold.acked_counter = self.acked_counter
                lo = max(0, at-origin-round(.050*self.fs))
                z, matched = self._finish_short_filter(audio[lo:], origin+lo, head.cfo_hz)
                start = round((at-origin-lo)*28800/self.fs) + 432*16
                frame = self.hold.quick_body(head, z, start, matched)
                if frame is not None:
                    self._body_attempted.add(at)
                    self._body_carrier_check = False
                    self._body(head, frame, origin, result)
                    self._body_heads.pop(at, None)
                    self.pending_body = None
            return result
        if normal_only:
            normal = self._normal(audio, origin, quick=True)
            if normal is not None:
                self._emit(normal, result)
            return result
        if short_only:
            onset = (self.clock.next_due-origin)/self.fs
            short = self._robust_short(audio, origin, onset, True, short_only=True)
            if short is not None:
                self._emit(short, result)
            return result
        if packet_head is None:
            word = self._word(audio, origin, provisional=True)
        else:
            word, _ = packet_head
            if word is not None and word.origin != origin:
                word = replace(word, origin=origin, first_chip=word.stream_sample-origin)
        if word:
            self._emit(word, result, audio, origin)
        if word_only:
            return result
        if not word and (self.clock.expects == Expect.PACKET
                         or self._reply_carrier(audio, origin)):
            self.clock.expects = Expect.PACKET
            obs = self._packet(audio, origin, partial=True)
            if obs:
                self._emit(obs, result)
        if word is None:
            self._grant_take(audio, origin, result)
            self._rung_slot_short(audio, origin, result)
        self._read_peer_normal(audio, origin, result)
        return result

    def _normal_follows(self):
        decoded = [o for o in self.observations if o.kind != Kind.WORD and o.frame is not None
                   and not o.provisional]
        return bool(decoded) and max(decoded, key=lambda o: o.stream_sample).kind == Kind.NORMAL

    def normal_short_timing(self, obs):
        if not (obs.kind == Kind.NORMAL and not obs.provisional and not obs.weak
                and not obs.unexpected and obs.placed and obs.header in ('A', 'B')
                and obs.form is not None and obs.form.startswith('normal-short')
                and obs.lattice >= p4short.NORMAL_ACQUIRE_KNEE):
            return False
        # Rule 1 / W00 00:48Z: an interior short alias cannot shorten an
        # established peer long. Our own preceding long is not that evidence.
        own_turn = max((e.stream_sample for e in self.emissions if e.role == Role.ISS), default=-1)
        peers = [o for o in self.observations if own_turn < o.stream_sample < obs.stream_sample
                 and o.kind in (Kind.NORMAL, Kind.LONG, Kind.CHIRP)
                 and not o.weak and not o.unexpected
                 and (not o.provisional and o.frame is not None
                      or o.kind in (Kind.LONG, Kind.CHIRP) and o.placed
                      and o.coherence >= p4short.NORMAL_ACQUIRE_KNEE)]
        peer_long = (self.last_emission is not None and self.last_emission.role == Role.IRS
                     and peers and max(peers, key=lambda o: o.stream_sample).kind
                     in (Kind.LONG, Kind.CHIRP))
        return not (peer_long or self._announced_short is not None
                    or self.has_normal_long(obs.stream_sample)
                    or self.sf8_prepared())

    def _normal_eligible(self):
        return (self.hold is not None and self.clock is not None
                and self.clock.expects == Expect.PACKET and self.clock.cycle_s in (self.timing.cycle_s, self.timing.period(Kind.LONG))
                and (len(self._peer_heads) >= 2 or self._had_irs_emission
                     or any(e.role == Role.IRS for e in self.emissions)
                     or self.last_emission is not None and self.last_emission.packet_reply))

    def _qam_work_eligible(self, entry):
        owner = entry.get('qam_owner')
        if owner is None:
            return True
        generation, expects, due, at = owner
        allowed = (self.admitted and self.clock is not None
                   and generation == self._train_generation and self.clock.expects == expects
                   and abs(self.clock.next_due-due) < self.fs//20
                   and (self._normal_eligible() or self.peer_normal_pending
                        and self.clock.expects == Expect.WORD)
                   and not entry['decoder']._expired())
        end = at+round(.805*self.fs)
        allowed = allowed and not any(a < end and b > at for a,b in self._scan_absolute_gaps())
        if not allowed:
            entry['decoder'].discard()
        return allowed

    def prepare_normal_short(self, audio, origin, *, body=None):
        fs = self.fs
        at, cfo = ((self.clock.next_due, self.clock.cfo_hz) if body is None
                   else (body.stream_sample, body.cfo_hz))
        lo = at-origin-round(.050*fs)
        if lo < 0 or fs != 48000:
            return
        samples = np.asarray(audio)[lo:]
        z = p4rx.audio_to_baseband(samples, fs)
        matched = p4rx.matched_filter(z*np.exp(-2j*np.pi*cfo*np.arange(len(z))/28800))
        self._short_prefix = (origin+lo, cfo, samples.copy(), z, matched)

    def _finish_short_filter(self, samples, start, frequency):
        prefix, self._short_prefix = self._short_prefix, None
        if prefix is not None:
            base, cfo, head, z, matched = prefix
            if (base == start and cfo == frequency
                    and np.array_equal(samples[:len(head)], head)):
                # Continue from 600 ms into the 750 ms prefix. The splice
                # tests 50 ms of overlap and discards both Hilbert edges.
                tail = samples[round(.600*self.fs):]
                joined = p4rx.splice_baseband(z, tail, self.fs, round(.600*p4rx.SAMPLE_RATE))
                if joined is not None:
                    z, join = joined
                    return z, p4rx.continue_matched(z, cfo, matched, join)
        return p4rx.audio_to_baseband(samples, self.fs), None

    def retry_normal(self, deadline):
        result = []
        for entry in self._normal_cache.values():
            obs = entry.get('obs')
            if obs is None or obs.stream_sample != self.hold.last or not entry.get('legacy'):
                continue
            self._resume_sl5(entry, deadline)
            if entry['obs'].frame is not None:
                self._emit(entry['obs'], result)
            break
        return result

    def _resume_sl5(self, entry, deadline):
        frame = self.hold._normal_decode(deadline)
        if frame is None and deadline is not None and self._normal_level in (None, 1):
            frame = self.hold.partial(deadline)
        if frame is not None:
            entry['decoder'] = None
            self._normal_level = 1
            entry['obs'] = replace(entry['obs'], frame=frame, form='normal-short/SL5')

    def _normal(self, audio, origin, *, predicted=None, quick=False):
        predicted = self.clock.next_due if predicted is None else predicted
        for old in list(self._normal_cache):
            if old < predicted-6*self.fs:
                del self._normal_cache[old]
        key = next((k for k in self._normal_cache if abs(k-predicted) < self.fs//20), predicted)
        entry = self._normal_cache.get(key)
        self.hold.acked_counter = self.acked_counter
        if entry is not None and entry.get('complete'):
            obs = entry.get('obs')
            if obs is None:
                return None
            if quick:
                return obs
            if not self._qam_work_eligible(entry):
                return replace(obs, frame=None, speedlevel=None)
            if (entry.get('legacy') and self.hold.kind == 'normal'
                    and self.hold.last == obs.stream_sample):
                deadline = self.normal_deadline(obs.stream_sample) if self.normal_deadline else None
                self._resume_sl5(entry, deadline)
                obs = entry['obs']
            if entry.get('decoder') is not None and not obs.frame:
                deadline = self.normal_deadline(obs.stream_sample) if self.normal_deadline else None
                frame = entry['decoder'].decode(deadline)
                if frame is not None:
                    self._normal_level = entry['decoder'].width
                    self.hold.reset('single-copy normal')
                    obs = entry['obs'] = replace(obs, frame=frame,
                        speedlevel='SL9/10-short' if self._normal_level == 4 else None,
                        form=_normal_form(self._normal_level))
            return obs
        lo = max(0, predicted-origin-round(.050*self.fs))
        if lo >= len(audio):
            self.normal_waiting = True
            return None
        z, matched = self._finish_short_filter(np.asarray(audio)[lo:], origin+lo, self.clock.cfo_hz)
        nominal = round((predicted-origin-lo)*28800/self.fs)+p4short.GEOM
        self._normal_baseband = (z, origin+lo, nominal)
        acquisition = (self.peer_onset is None
                       or self.last_emission is not None and self.last_emission.packet_reply)
        offsets = None
        if quick:
            acquisition = False
        elif self.last_emission is not None and self.last_emission.packet_reply:
            # A reply can start before the predicted word slot. Read complete
            # placements now without waiting for the latest possible onset.
            offsets = [o for o in p4short.WIDE if p4short.complete(z, nominal+int(o))]
            if not offsets:
                self.normal_waiting = True
                return None
        result = p4short.place_short(z, nominal, self.clock.cfo_hz,
                                    acquisition=acquisition, offsets=offsets, matched=matched)
        if (not acquisition and result is not None
                and result[0] < p4short.NORMAL_ACQUIRE_KNEE):
            if quick:
                return None
            offsets = [o for o in p4short.WIDE if p4short.complete(z, nominal+o)]
            recovered = p4short.place_short(z, nominal, self.clock.cfo_hz,
                                            acquisition=True, offsets=offsets)
            # A marginal tracked placement remains usable if acquisition fails.
            # SL7's 2045 c5 needs this retry even above the tracking knee.
            if (result[0] < p4short.NORMAL_COHERENCE_KNEE
                    or recovered[0] >= p4short.NORMAL_ACQUIRE_KNEE):
                acquisition = True
                result = recovered
        self.normal_waiting = result is None
        if result is None:
            self._normal_cache[key] = dict(complete=False)
            return None
        coherence, training, cfo = result
        self.normal_coherence = coherence
        self._normal_cache[key] = entry = dict(complete=True, obs=None)
        knee = p4short.NORMAL_ACQUIRE_KNEE if acquisition else p4short.NORMAL_COHERENCE_KNEE
        if coherence < knee:
            if offsets is not None and len(offsets) < len(p4short.WIDE):
                entry['complete'] = False
                self.normal_waiting = True
            return None
        equalized = []
        scored = p4short.short_scores(z, first_training_start=training, frequency_offset=cfo, refine=0,
                                     on_equalized=lambda symbols, noise: equalized.extend((symbols, noise)))
        if scored is None:
            entry['complete'] = False
            self.normal_waiting = True
            return None
        at = predicted+round((training-nominal)*self.fs/28800)
        heard = p4shorttx.read_header(z, training, cfo)
        if heard is not None:
            self.live_events.append(dict(event='normal-header', at=at, header=heard[0],
                                         a=round(heard[1], 3), b=round(heard[2], 3)))
        obs = Observation(Kind.NORMAL, self.fs, origin, at-origin, at, .805, cfo,
                          coherence, lattice=coherence, placed=True, form='normal-short',
                          header=heard[0] if heard is not None else None)
        deadline = self.normal_deadline(at) if self.normal_deadline else None
        ranked = p4shortlevels.candidates(*equalized, scored[2], self._normal_level, qam=True)
        copy_models = tuple((str(width), fields, (('field', 0, len(fields)),), ())
                            for width, fields in ranked)
        qam = any(width == 4 and p4shortlevels.agreement(fields)
                  >= p4shortlevels.LEVEL_CHANGE_AGREEMENT for width, fields in ranked)
        if not qam:
            ranked = [pair for pair in ranked if pair[0] != 4]
        frame = None
        form = 'normal-short'
        if not qam and (ranked[0][0] == 1 or p4shortlevels.agreement(ranked[0][1])
                       < p4shortlevels.LEVEL_CHANGE_AGREEMENT):
            entry['legacy'] = True
            frame = self.hold.normal(at, training-nominal, cfo, coherence, scored[2],
                                     (z, nominal, self.clock.cfo_hz, at), deadline=deadline,
                                     first=heard is not None and heard[0] == 'A', quick=quick)
            if not quick and frame is None and deadline is not None and self._normal_level in (None, 1):
                # With no level change established, the last winning level
                # predicts the form. On 24 tapes, after SL5 (or none) SL5 read
                # 1041 of 1226 such copies and SL7/SL8 none; after SL7, SL5
                # read none of 28. Its iterations get the allowance first.
                frame = self.hold.partial(deadline)
            if frame is not None:
                self._normal_level = 1
                form = 'normal-short/SL5'
            ranked = [pair for pair in ranked if pair[0] != 1]
        if frame is None:
            decoder_type = p4shortlevels.QamShortDecode if qam else p4shortlevels.ShortDecode
            entry['decoder'] = decoder_type(
                ranked, costs=self._normal_costs, events=self.hold.events, at=at,
                status_ok=self.hold.status_ok, now=self.hold.now)
            if not qam:
                entry['decoder'] = p4shortlevels.FadingShortDecode(entry['decoder'], z, training, cfo)
            if qam:
                entry['qam_owner'] = (self._train_generation, self.clock.expects,
                                      self.clock.next_due, at)
                entry['decoder'].status_ok = lambda frame, **kwargs: (
                    self._qam_work_eligible(entry)
                    and self._normal_status_current(frame, **kwargs))
            # QAM's candidate domain expires with the original answer.
            if not quick or qam:
                frame = entry['decoder'].decode(deadline)
            if frame is not None:
                self._normal_level = entry['decoder'].width
                form = _normal_form(self._normal_level)
                self.hold.reset('single-copy normal')
        obs = self._copy_evidence(obs, copy_models)
        entry['obs'] = replace(obs, frame=frame,
            speedlevel='SL9/10-short' if frame is not None and self._normal_level == 4 else None,
            form=form)
        return entry['obs']

    def _normal_status_current(self, frame, **kwargs):
        self.hold.acked_counter = self.acked_counter
        return self.hold.status_ok(frame, **kwargs)

    def refine(self, *, deadline=None):
        body_work = (self.hold is not None and self.hold.kind == 'body'
                     and self.hold.work is not None and self.hold.frame is None)
        started = monotonic()
        limit = started+.250 if deadline is None else deadline
        frame = self.hold.refine(deadline=limit) if self.hold is not None else None
        if body_work:
            self.live_events.append(dict(event='body decode', stage='refine', at=self.hold.last,
                elapsed_ms=1000*(monotonic()-started), accepted=frame is not None,
                budget_ms=None if deadline is None else 1000*(deadline-started),
                copies=len(self.hold.members)))
        result = []
        if frame is not None and self.hold.kind == 'normal':
            for entry in self._normal_cache.values():
                obs = entry.get('obs')
                if obs is not None and obs.stream_sample == self.hold.last:
                    entry['obs'] = replace(obs, frame=frame)
                    self._emit(entry['obs'], result)
        elif frame is not None and self.hold.kind == 'body':
            head = self._classification(self.hold.last)
            if head is not None and head.word == 'Y27' and not head.provisional:
                self._body(head, frame, head.origin, result)
        latest = self._normal_cache.get(max(self._normal_cache, default=0))
        for entry in (() if latest is None else (latest,)):
            decoder = entry.get('decoder')
            obs = entry.get('obs')
            if obs is not None and decoder is not None and not decoder.done and obs.frame is None:
                if not self._qam_work_eligible(entry):
                    continue
                normal_limit = limit
                if isinstance(decoder, p4shortlevels.QamShortDecode) and self.normal_deadline:
                    normal_limit = min(normal_limit, self.normal_deadline(obs.stream_sample))
                frame = decoder.decode(normal_limit)
                if frame is not None:
                    self._normal_level = decoder.width
                    self.hold.reset('single-copy normal')
                    entry['obs'] = replace(obs, frame=frame,
                        speedlevel='SL9/10-short' if decoder.width == 4 else None,
                        form=_normal_form(decoder.width))
                    self._emit(entry['obs'], result)
        with p4longdecode.cpu_slice(limit-monotonic()) as cpu_end:
            self._refine_longs(result, limit, cpu_end)
        return result

    def _refine_longs(self, result, limit, cpu_end):
        for entry in sorted(self._long_jobs.values(),
                            key=lambda row: row['obs'].coherence, reverse=True):
            if monotonic() >= limit or thread_time() >= cpu_end:
                break
            if entry['search'] is None or not entry['search'].done:
                obs = self._advance_long(entry, deadline=limit, relaxed=True)
                if obs is not None:
                    self._emit(obs, result)
        # A failed splice or an expired frontend may not have constructed an
        # engine job yet. Retained complete input belongs to this same bounded
        # relaxed scheduler, never a late current-slot publication path.
        for saved in tuple(self._long_inputs.values()):
            if monotonic() >= limit or thread_time() >= cpu_end:
                break
            if saved['tried'] or saved['generation'] != self._long_generation:
                continue
            if any(entry['result'] is not None and entry['result'].frame is not None
                   and abs(entry['obs'].stream_sample-saved['clock'].next_due) < self.fs//20
                   for entry in self._long_jobs.values()):
                saved['tried'] = True
                continue
            deferred = self._long_admission_deferred
            self._long_relaxed_deadline = limit
            try:
                with self.scoped_clock(saved['clock']):
                    # Classification/fall-through needs time before the
                    # family-specific frontend can enforce its own reserve.
                    if self._long_work_expired(self.clock.next_due,
                            reserve_s=.015+max(self._long_frontend_seconds(sf8=True),
                                              self._long_frontend_seconds(fallback=True))):
                        continue
                    obs = self._packet(saved['audio'], saved['origin'], long_fallback=True)
                    if obs is not None and obs.frame is not None:
                        self._emit(obs, result)
                # Spending the remaining slice before constructing a job is
                # a deferral, not a negative result for this retained input.
                saved['tried'] = (monotonic() < limit
                                  and self._long_admission_deferred == deferred)
            finally:
                self._long_relaxed_deadline = None

    def _body(self, head, frame, origin, result):
        if head.extent_s is None:
            self._emit(replace(head, extent_s=.796), result)
        self._emit(Observation(
            Kind.BODY, self.fs, origin, head.stream_sample-origin,
            head.stream_sample, .796, head.cfo_hz-p4words.CARRIER_HZ["Y27"], head.coherence,
            after=head.stream_sample, frame=frame, form='body'), result)

    def _remember_long(self, frame, member, onset):
        coded = p4longdecode.codeword(frame, member.geometry)
        if any(row[3] > onset for row in self._remembered_longs.values()):
            return coded
        g = member.geometry
        identity = (g.speedlevel, frame.status.byte, frame.data)
        current = {key: row for key, row in self._remembered_longs.items() if row[3] == onset}
        current[identity] = (frame, g, coded, onset, self._long_generation)
        self._remembered_longs = current
        return coded

    def _long_agreement(self, members, onset):
        matches = {}
        for identity, (frame, g, coded, previous, generation) in self._remembered_longs.items():
            if (generation != self._long_generation or
                    abs(onset-previous-round(self.timing.period(Kind.LONG)*self.fs)) > self.fs//20):
                continue
            for member in members:
                if member.geometry != g:
                    continue
                support = []
                for _, lo, hi in g.regions:
                    scores = member.fields[lo:hi]
                    total = np.sum(abs(scores))
                    support.append(float(scores @ (1-2.0*coded[lo:hi])/total) if total else 0.)
                status = slice(8*g.data_bytes, 8*(g.data_bytes+1))
                scores = member.fields[status]
                reliable = abs(scores) >= 2
                compatible = not np.any(((scores < 0) != coded[status]) & reliable)
                if min(support) >= .70 and compatible:
                    matches[identity] = (frame, member)
        return next(iter(matches.values())) if len(matches) == 1 else None

    def _long_run(self, form, copy, own):
        """The copies of this packet up to this one, ending with it."""
        if any(a < copy.at+round(3.282*self.fs) and b > copy.at for a, b in self.capture_gaps):
            return (copy,)
        return self._long_copies.setdefault(form, p4combine.Copies(self.fs, self.timing)).add(copy, own)

    def _start_long(self, key, members, obs, *, trials=(), replace_members=False):
        """A decode job: `trials` in order, then the full domain `members`, or
        a callable that yields it a group at a time once the trials are done."""
        entry = self._long_jobs.get(key)
        if entry is None or replace_members:
            built = () if callable(members) else tuple(members)
            obs = self._copy_evidence(obs, (
                (str(m.geometry.speedlevel), m.fields, m.geometry.regions,
                 (m.quarter_turn, m.weighting, m.polarity, m.label))
                for m in built or self._trial_members(trials)))
            job = dict(search=None if callable(members) else
                       p4longdecode.LongSearch(built, policy='live'),
                       domain=members() if callable(members) else None, built=[],
                       trials=trials, obs=obs, result=None)
            if entry is not None:
                entry.update(job)
                return entry
            # Placement refines the evidence, not the physical slot's grant.
            # Looking up a newly placed onset here would start a fresh wall
            # allowance after the frontend has already spent receive time.
            entry = dict(job, limits=self.long_deadline(key[0], sf8=obs.sf8)
                         if self.long_deadline else None)
            self._long_jobs = {k: v for k, v in self._long_jobs.items()
                               if k[0] >= key[0]-6*self.fs}
            self._long_jobs[key] = entry
        return entry

    @staticmethod
    def _trial_members(trials):
        return tuple(m for trial in trials if trial.copies == 1 for m in trial.search.members)

    def _copy_evidence(self, obs, models):
        """Compare raw physical copies, never decoder posteriors or sums.

        Use the existing long-repeat agreement bound in both directions and
        every coding region, including reliable status bits. A scalar quality
        diagnostic, header alone, or missing packet cannot supply this proof.
        """
        models = tuple(models)
        family = 'sf8' if obs.sf8 else obs.form or obs.kind
        key = (self._long_generation, obs.kind, family)
        history = self._copy_history
        copies = history.get(key, {})
        prior = [at for at in copies if at < obs.stream_sample]
        old = copies[max(prior)] if prior else None
        repeat = None
        if old is not None:
            previous, before = old
            cycle = round((self.timing.period(Kind.LONG) if obs.kind == Kind.LONG else self.timing.cycle_s)*self.fs)
            clean = (abs(obs.stream_sample-previous.stream_sample-cycle) <= self.fs//20
                and abs(obs.cfo_hz-previous.cfo_hz) <= 1.
                and not (obs.kind == Kind.NORMAL and obs.header == 'A')
                and not any(a < o.stream_sample+round(o.duration_s*self.fs)
                            and b > o.stream_sample
                            for o in (previous, obs) for a, b in self.capture_gaps))
            if clean:
                for form, fields, regions, variant in models:
                    for old_form, old_fields, _, old_variant in before:
                        if form != old_form or variant != old_variant or len(fields) != len(old_fields):
                            continue
                        # A similar padded field with one changed reliable
                        # source/status bit is not the same packet either.
                        reliable = (abs(fields) >= 2) & (abs(old_fields) >= 2)
                        if np.any(((fields < 0) != (old_fields < 0)) & reliable):
                            continue
                        if all(np.any(a := fields[lo:hi]) and np.any(b := old_fields[lo:hi])
                               and a @ np.where(b < 0, -1., 1.) >= .70*np.sum(abs(a))
                               and b @ np.where(a < 0, -1., 1.) >= .70*np.sum(abs(b))
                               for _, lo, hi in regions):
                            repeat = previous.stream_sample
                            break
                    if repeat is not None:
                        break
        history = {k: {at: row for at, row in v.items() if at >= obs.stream_sample-4*self.fs}
                   for k, v in history.items() if k[0] == self._long_generation}
        # A fuller read replaces this physical copy's model; it is never
        # counted as another copy and cannot freeze an incomplete prefix.
        history.setdefault(key, {})[obs.stream_sample] = (obs, models)
        self._copy_history = history
        return replace(obs, repeat_of=repeat)

    def _long_work_expired(self, onset, *, sf8=False, reserve_s=0.):
        if self._long_relaxed_deadline is not None:
            limit = self._long_relaxed_deadline
        elif self.long_deadline is not None:
            limit = self.long_deadline(onset, sf8=sf8).work_limit()
        else:
            return False
        expired = limit <= monotonic()+reserve_s
        if expired and reserve_s:
            self._long_admission_deferred += 1
        return expired

    def _frontend_key(self, form):
        """What a form's preparation is measured under: with this slot's head
        in hand only the rest of the work is left."""
        head = self._long_head() if form != 'others' else None
        return (form, 'head') if head is not None and ('spread' in head) == (form == 'sf16') else form

    def _frontend_cost(self, form, unmeasured=0.):
        known, key = self._long_frontend_s, self._frontend_key(form)
        if key in known:
            return known[key]
        if key != form:
            return known.get(form, unmeasured)
        rest = known.get((form, 'head'))
        return unmeasured if rest is None else rest+self._long_head_s[form == 'sf16']

    def _measured_frontend(self, form, seconds):
        key = self._frontend_key(form)
        known = seconds if self._frontends_refused.pop(key, ()) else self._long_frontend_s.get(key, seconds)
        self._long_frontend_s[key] = min(seconds, known)

    def _frontend_fits(self, form):
        """Whether preparing this form can end before the slot's work does. One
        that cannot would hold the key; the slot is read behind it instead.

        A refused form is not measured, so one slow preparation would refuse
        every later slot. Each slot refused takes a fifth off its cost, until
        it runs and is measured again. The search for others is measured
        behind the key."""
        cost = self._frontend_cost(form, max(self._long_frontend_s.values(), default=0.))
        onset = self.clock.next_due
        # A head not measured yet is judged, and refused, on the whole form's cost.
        key = self._frontend_key(form)
        key = key if key in self._long_frontend_s else form
        refused = self._frontends_refused.get(key, set())
        fits = not self._long_work_expired(onset, sf8=form == 'sf8',
                                           reserve_s=cost*.8**len(refused-{onset}))
        if not fits and form != 'others':
            self._frontends_refused[key] = refused | {onset}
        return fits

    def _long_frontend_seconds(self, *, sf8=False, fallback=False):
        # Full SF8/SF16 frontends measured 33/27 ms; prepared finishes are
        # bounded separately. Include conversion and member construction.
        key = self.clock.next_due, self.clock.cfo_hz
        if sf8:
            prepared = self._sf8_prepared.get(key)
            return .010 if prepared is not None else max(.045, self._frontend_cost('sf8'))
        prepared = key in self._long_prepared
        failed = self._robust_long_cache.get(key, {}).get('splice_failed')
        return (.015 if prepared and not (fallback and failed) else
                max(.040, self._frontend_cost('sf16')))

    def _advance_long(self, entry, *, deadline=None, relaxed=False):
        if self._long_relaxed_deadline is not None:
            relaxed = True
            deadline = self._long_relaxed_deadline
        obs, search, limits = entry['obs'], entry['search'], entry['limits']
        if obs.frame is not None:
            return obs
        if not relaxed:
            if limits is not None:
                deadline = limits.work_limit()
                if self._watch_read_generation is not None:
                    # The side read owes packet fall-through and feed before
                    # its independent parent's decision. Keep that work in
                    # this grant as well as the numerical search.
                    deadline -= .015
            elif obs.sf8 and self.sf8_deadline:
                deadline = self.sf8_deadline(obs.stream_sample)-.005
            matched = self._long_agreement(
                (*self._trial_members(entry.get('trials', ())),
                 *(search.members if search is not None else ())), obs.stream_sample)
        else:
            matched = None
        started = monotonic()
        trial = None
        if matched is None:
            trial, result = self._run_trials(entry, deadline)
            if trial is None and search is None:
                if self._build_domain(entry, deadline):
                    search = entry['search'] = p4longdecode.LongSearch(entry['built'], policy='live')
                else:
                    trial = entry['trials'][-1]
                    result = replace(trial.advance(deadline), state='incomplete')
        if trial is not None:
            entry['result'] = result
            frame, search = result.frame, trial.search
            member = (search.members[result.selected_provenance.member_index]
                      if frame is not None else None)
        elif matched is None:
            with self._constituent_budget(search, obs, deadline):
                result = search.advance(deadline=deadline)
            entry['result'] = result = p4combine.checked(
                result, search.members, [m.fields for m in search.members])
            frame = result.frame
            member = (search.members[result.selected_provenance.member_index]
                      if frame is not None else None)
        else:
            frame, member = matched
            result = None
        if frame is not None:
            self._long_named = (obs.stream_sample, 'sf8' if obs.sf8 else
                                'normal' if member.geometry.speedlevel > 4 else 'sf16')
            if search is not None and trial is None:
                entry['selected_member'] = next((i for i, candidate in enumerate(search.members)
                                                 if candidate is member), None)
            if member.geometry.speedlevel <= 3 and member.label:
                shift = round((int(member.label)-20)*self.fs/112.5)
                obs = replace(obs, first_chip=obs.first_chip+shift,
                              stream_sample=obs.stream_sample+shift)
            coded = self._remember_long(frame, member, obs.stream_sample)
            copies = self._long_copies.get('sf8' if obs.sf8 else
                                           'normal' if member.geometry.speedlevel > 4 else 'sf16')
            if copies is not None:
                copies.read(obs.stream_sample, coded, member.geometry)
        agreement = corrected_bits = None
        if frame is not None:
            g = member.geometry
            corrected_bits = int(np.count_nonzero((member.fields[:g.systematic] < 0)
                                                 != coded[:g.systematic]))
            agreement = min(float(member.fields[lo:hi] @ (1-2.0*coded[lo:hi])
                                  / np.sum(abs(member.fields[lo:hi])))
                            if np.any(member.fields[lo:hi]) else 0.
                            for _, lo, hi in g.regions)
        # Re-encoding and diagnostics are part of finalization too. Check the
        # publication limit after that work, immediately before exposing CRC.
        timely = (not relaxed and (limits is None or limits.publishable())
                  and (not obs.sf8 or self.sf8_deadline is None or
                       monotonic()+.005 <= self.sf8_deadline(obs.stream_sample)))
        if frame is not None:
            sl = member.geometry.speedlevel
            # WS8EOC 18:21Z, 49.760: a late CRC-valid long is still
            # peer evidence (rows 7/35); only its original key deadline expired.
            entry['obs'] = replace(obs, frame=frame, provisional=False, placed=True,
                late_decode=not timely,
                speedlevel=str(sl) if sl < 4 else f'SL{sl}-long',
                form=f"{'robust' if sl <= 4 else 'normal'}-long/SL{sl}")
        stop_level, skipped = (result.level_stop if result is not None and result.level_stop
                               else (None, None))
        self.live_events.append(dict(event='long-engine', at=obs.stream_sample,
            state='repeat' if matched else result.state,
            tier=None if result is None else result.completed_tier,
            iteration=None if result is None or result.selected_provenance is None
                else result.selected_provenance.iteration,
            level_stop=stop_level, skipped_members=skipped,
            copies=trial.copies if trial is not None else None if member is None else 1,
            polarity=None if member is None else member.polarity,
            crc_valid=frame is not None, timely=timely, relaxed=relaxed,
            agreement=agreement, corrected_bits=corrected_bits,
            members=0 if search is None else len(search.members), elapsed_ms=1000*(monotonic()-started),
            budget_overrun_keyable=bool(frame is not None and timely and limits is not None
                                       and limits.work.remaining() < 0)))
        return entry['obs'] if entry['obs'].frame is not None else None

    @staticmethod
    @contextmanager
    def _constituent_budget(search, obs, deadline, reserve=0.):
        """Run the systematic tier when a constituent cannot fit after
        the tail check. Restore the grant for the read behind the key."""
        budget = search.component_budget
        if obs.sf8:
            reserve = .010
        if reserve and deadline is not None and deadline-monotonic() < reserve:
            search.component_budget = search.calls if budget is None else min(search.calls, budget)
        try:
            yield
        finally:
            search.component_budget = budget

    @classmethod
    def _run_trials(cls, entry, deadline):
        """Run the trials left, up to one that reads or runs out of time."""
        for trial in entry.get('trials', ()):
            if not trial.search.done:
                # The Python trellis can spend a whole normal tail fit
                # on its first constituent before checking the clock again.
                reserve = entry.get('tail_s', 0.) if p4longdecode.p4longnative.backend is None else 0.
                with cls._constituent_budget(trial.search, entry['obs'], deadline, reserve):
                    result = trial.advance(deadline)
                if result.frame is not None or not trial.search.done:
                    return trial, result
        return None, None

    @staticmethod
    def _build_domain(entry, deadline):
        """Demap a normal long's full domain a constellation at a time, while
        10 ms are left to search it. Whether all of it is built; a later read
        goes on from here."""
        while deadline is None or deadline-monotonic() > .010:
            group = next(entry['domain'], None)
            if group is None:
                return True
            entry['built'] += group
        return False

    @staticmethod
    def _settled(entry):
        """Whether the header names the placed carrier, over one a training
        spacing off."""
        headers = entry.get('headers')
        return bool(headers) and headers[0]['clear'] and all(
            header['score']+LONG_HEADER_MARGIN <= headers[0]['score'] for header in headers[1:])

    def _unprepared_normal_long(self, base_origin):
        """The incomplete normal entry a baseband from base_origin could prepare.

        _finish_normal_long splices only on an exact 28.8 kHz phase, so a base
        that misses it would cost a conversion every cycle for nothing.
        """
        predicted, fs = self.clock.next_due, self.fs
        if (predicted+round(3.*fs)-base_origin)*28800 % fs:
            return None
        entry = next((row for key, row in self._long_cache.items()
                      if row.get('kind') == 'normal' and not row.get('complete')
                      and abs(key[0]-predicted) < fs//20), None)
        return None if entry is None or 'prepared' in entry else entry

    def _prepare_normal_long_window(self, audio, origin):
        # SF8 supplied no baseband: use the frontend's own 50 ms pre-roll,
        # which our answer, ending 86-98 ms before the onset, leaves clear.
        predicted, fs = self.clock.next_due, self.fs
        begin, end = predicted-origin-round(.050*fs), predicted-origin+round(p4oracle.LONG_PREFIX_S*fs)
        if (begin < 0 or len(audio) < end
                or any(a < origin+end and b > origin+begin for a, b in self.capture_gaps)
                or self._unprepared_normal_long(origin+begin) is None):
            return
        self._prepare_normal_long(p4rx.audio_to_baseband(np.asarray(audio)[begin:end], fs),
                                  origin+begin)

    def _prepare_normal_long(self, z, base_origin, filtered=None):
        """Retain pilot/filter work, never early fitted fields or decisions."""
        predicted, fs = self.clock.next_due, self.fs
        entry = self._unprepared_normal_long(base_origin)
        if entry is None:
            return
        started = monotonic()
        start = entry['start']+round((entry['base_origin']-base_origin)*28800/fs)
        rows = self._normal_long_rows(z, entry, base_origin, trainings=24, filtered=filtered)
        entry['prepared'] = dict(z=z, base_origin=base_origin, rows=rows, start=start)
        self._preparation_status('normal', 'prepared', 'filter-windows', predicted,
                                  elapsed_ms=1000*(monotonic()-started))

    def _normal_long_rows(self, z, entry, base_origin, *, trainings, filtered=None):
        """Each carrier this normal long may be on: (carrier, placement, z's
        matched filter there, z's matched filter at the placed carrier)."""
        start = entry['start']+round((entry['base_origin']-base_origin)*28800/self.fs)
        known, join = filtered or ({}, None)
        rows = []
        for cfo in (entry['cfo'], *([entry['cfo']-1800/239, entry['cfo']+1800/239]
                                   if entry.get('alias') and not self._settled(entry) else [])):
            early, matched, fitted = known.get(cfo, (None, None, None))

            def filtered_at(frequency, head):
                return (p4rx.continue_matched(z, frequency, head, join) if head is not None else
                        p4rx.matched_filter(z*np.exp(-2j*np.pi*frequency*np.arange(len(z))/28800)))
            matched = filtered_at(cfo, matched)
            placement = p4short.place_long_matched(matched, start, cfo,
                                                  offsets=p4short.NARROW, trainings=trainings)
            refined = placement[2]
            fitted = (matched if refined == cfo else filtered_at(
                refined, fitted if early is not None and early[2] == refined else None))
            rows.append((cfo, placement, matched, fitted))
        return rows

    def _finish_normal_long(self, prepared, audio, origin):
        """Splice causal filter windows before the final all-25-pilot fit."""
        fs, predicted = self.fs, self.clock.next_due
        base = prepared['base_origin']
        tail_origin = predicted+round(3.*fs)
        begin = tail_origin-origin
        if begin < 0 or len(audio) <= begin:
            return None
        # Keep the resampler's input phase exact; unsupported rates use the
        # ordinary full-window frontend rather than a fractional splice.
        offset = round((tail_origin-base)*28800/fs)
        if abs(offset-(tail_origin-base)*28800/fs) > 1e-9:
            return None
        joined = p4rx.splice_baseband(prepared['z'], np.asarray(audio)[begin:], fs, offset)
        if joined is None:
            return None
        z, join = joined
        placements, matched_rows = [], []
        for cfo, early, head, fitted in prepared['rows']:
            matched = p4rx.continue_matched(z, cfo, head, join)
            placed = p4short.place_long_matched(matched, prepared['start'], cfo,
                                               offsets=p4short.NARROW, trainings=25)
            placements.append(placed)
            if placed[2] == early[2]:
                matched_rows.append(p4rx.continue_matched(z, early[2], fitted, join))
            elif placed[2] == cfo:
                matched_rows.append(matched)
            else:
                matched_rows.append(None)
        ranked = sorted(zip(placements, matched_rows), key=lambda row: row[0][0], reverse=True)
        self._preparation_status('normal', 'finished', 'filter-windows', predicted,
            carriers=len(ranked), retained_carriers=sum(row[1] is not None for row in ranked))
        return z, base, [row[0] for row in ranked], [row[1] for row in ranked]

    @staticmethod
    def _normal_header(z, start, cfo):
        """The header ahead of a placed normal long, matched to each level's and
        to a repeat's."""
        header = start+128+16*(np.arange(p4longtx.HEADER_CHIPS)-p4longtx.HEADER_CHIPS)
        absent = dict(level=None, a=0., rq=0., score=0., clear=False, opens=False)
        if header[0] < 0 or header[-1] >= len(z):
            return absent
        chips = p4rx.matched_filter(z[:header[-1]+1] * np.exp(
            -2j*np.pi*cfo*np.arange(header[-1]+1)/28800))[header]
        energy = np.sqrt(np.vdot(chips, chips).real*p4longtx.HEADER_CHIPS)
        if not energy:
            return absent
        profiles = {sl: float(abs(np.vdot(p4longtx.header(False, sl), chips))/energy)
                    for sl in range(5, 11)}
        level = max(profiles, key=profiles.get)
        a = profiles.pop(level)
        rq = float(abs(np.vdot(p4longtx.HEADER_REPEAT, chips))/energy)
        other = max(profiles.values())
        return dict(level=level, a=a, rq=rq, score=max(a, rq),
                    clear=max(a, rq) >= max(min(a, rq), other)+LONG_HEADER_MARGIN,
                    opens=a >= max(rq, other)+LONG_HEADER_MARGIN)

    def _normal_trials(self, z, placement, matched, at, opens, level):
        _, start, cfo = placement
        if len(z) < start+p4long.LAYOUT.total_symbols*16+128:
            return ()
        if matched is None:
            matched = p4rx.matched_filter(z*np.exp(-2j*np.pi*cfo*np.arange(len(z))/28800))
        body = p4track.body(matched, int(start))
        if body is None:
            return ()
        symbols, noise = body
        opens = opens and p4longrates.available(level)
        run = self._long_run('normal', p4combine.Copy(at, symbols/noise, 1/noise, opens,
                                                      level if opens else None),
                             lambda sl: p4longrates.level_members(symbols, noise, (sl,)))
        weight = np.sum([copy.weight for copy in run], axis=0)
        total = np.sum([copy.symbols for copy in run], axis=0)/weight
        level = p4combine.level(run)
        levels = (p4longrates.likely_levels(total, 1/weight) if level is None else (level,))
        if not levels:
            return ()
        single = p4longrates.level_members(symbols, noise, levels)
        trials = (p4combine.Trial(single),)
        if len(run) > 1:
            trials = (p4combine.Trial(p4longrates.level_members(total, 1/weight, levels),
                                      single, len(run)), *trials)
        return trials

    def _normal_long(self, audio, origin, *, partial=False, alias=False):
        started = monotonic()
        predicted, fs = self.clock.next_due, self.fs
        self._long_cache = {k: v for k, v in self._long_cache.items()
                            if k[0] >= predicted-6*fs}
        key = next((k for k, v in self._long_cache.items()
                    if v.get('kind') == 'normal' and abs(k[0]-predicted) < fs//20),
                   (predicted, self.clock.cfo_hz))
        entry = self._long_cache.get(key)
        end = origin+len(audio)
        if entry is not None and (entry.get('obs') is None
                                  or entry.get('complete') or end <= entry['end']):
            return entry.get('obs'), entry['coherence']
        expand_alias = (entry is not None and alias and not entry.get('alias')
                        and not self._settled(entry))
        finished = (self._finish_normal_long(entry['prepared'], audio, origin)
                    if entry is not None and 'prepared' in entry
                    and not partial and not expand_alias else None)
        if finished is not None:
            z, base_origin, ready_placements, matched_rows = finished
            nominal = round((predicted-base_origin)*28800/fs)+p4short.GEOM
        elif self._normal_baseband is not None:
            z, base_origin, nominal = self._normal_baseband
        else:
            lo = max(0, predicted-origin-round(.050*fs))
            available = np.asarray(audio)[lo:]
            if len(available) == 0:
                return None, 0.
            z = p4rx.audio_to_baseband(available, fs)
            base_origin = origin+lo
            nominal = round((predicted-base_origin)*28800/fs)+p4short.GEOM
        if expand_alias:
            entry['alias'] = True
            entry.pop('prepared', None)
        if entry is None:
            offsets = p4short.WIDE
            placed = p4short.place_long(z, nominal, self.clock.cfo_hz, offsets=offsets, trainings=5)
            unresolved_carrier = placed[0] < .45 and alias
            if unresolved_carrier:
                alternatives = [p4short.place_long(z, nominal, self.clock.cfo_hz+step,
                                    offsets=offsets, trainings=5) for step in (-1800/239, 1800/239)]
                placed = max((placed, *alternatives), key=lambda x: x[0])
                if placed[0] < .60:
                    return None, placed[0]
            elif placed[0] < .45:
                return None, placed[0]
            coherence, start, cfo = placed
            at = predicted+round((start-nominal)*fs/28800)
            obs = Observation(Kind.LONG, fs, origin, at-origin, at,
                              (end-at)/fs, cfo, coherence, provisional=True,
                              lattice=coherence, placed=False, form='normal-long',
                              header=self._long_header(z, start, cfo, at))
            entry = dict(kind='normal', obs=obs, coherence=coherence, end=end,
                         start=start, base_origin=base_origin, cfo=cfo,
                         complete=False, alias=alias)
            self._long_cache[key] = entry
            self.clock.cycle_s = self.timing.period(Kind.LONG)
            self._protect_peer_packet(at, Kind.LONG)
            self.clock.misses = 0
            self.live_events.append(dict(event='long-candidate', at=at,
                                         coherence=coherence, trainings=5))
        start = entry['start'] + round((entry['base_origin']-base_origin)*28800/fs)
        if partial or len(z) < start+p4long.LAYOUT.total_symbols*16+128:
            entry['end'] = end
            if 'headers' not in entry and len(z) > start+128:
                entry['headers'] = [self._normal_header(z, start, entry['cfo']+step)
                                    for step in (0., -1800/239, 1800/239)]
            return entry['obs'], entry['coherence']
        placed = (ready_placements[0] if finished is not None else
                  p4short.place_long(z, start, entry['cfo'], offsets=p4short.NARROW, trainings=25))
        placements = ready_placements if finished is not None else [placed]
        if entry.get('alias') and not self._settled(entry) and finished is None:
            placements += [p4short.place_long(z, start, entry['cfo']+step,
                offsets=p4short.NARROW, trainings=25) for step in (-1800/239, 1800/239)]
            placements.sort(key=lambda row: row[0], reverse=True)
            placed = placements[0]
        entry['end'] = end
        entry['complete'] = True
        # A carrier one training spacing off fits the trainings almost as well,
        # but not the header.
        headers = [self._normal_header(z, int(start), cfo) for _, start, cfo in placements]
        lead = max(range(len(headers)), key=lambda i: headers[i]['score'])
        if headers[lead]['score'] >= headers[0]['score']+LONG_HEADER_MARGIN:
            placements = [placements[lead], *placements[:lead], *placements[lead+1:]]
            if finished is not None:
                matched_rows = [matched_rows[lead], *matched_rows[:lead], *matched_rows[lead+1:]]
            headers[0] = headers[lead]
        header = headers[0]
        coherence, start, cfo = placements[0]
        opens, level = header['opens'], header['level']
        if header['score']:
            self._log_header(header, entry['obs'].stream_sample)
            entry['obs'] = replace(entry['obs'],
                                   header=self._header_name(header) or entry['obs'].header)
        members, member_placements = [], []

        def domain():
            for index, placement in enumerate(placements):
                retained = matched_rows[index] if finished is not None else None
                observed = (p4longrates.observe_matched_body(retained/np.max(abs(z)),
                                first_training_start=int(placement[1]),
                                frequency_offset=placement[2], input_samples=len(z))
                            if retained is not None else
                            p4longrates.observe_body(z, first_training_start=int(placement[1]),
                                                   frequency_offset=placement[2]))
                if observed is not None:
                    # Rule 1 / cache gate: skip uncached peer profiles
                    # without building; no stock tape specifies this local limit.
                    for sl in p4longrates.LEVELS:
                        if not p4longrates.available(sl) and sl not in self._uncached_long_levels:
                            self._uncached_long_levels.add(sl)
                            self.live_events.append(dict(event='long-profile-unavailable',
                                speedlevel=sl, reason='C2 permutation not cached'))
                    for group in p4longrates.member_groups(observed):
                        members.extend(group)
                        member_placements.extend([placement]*len(group))
                        yield group

        at = entry['obs'].stream_sample
        trials = self._normal_trials(z, placements[0],
            matched_rows[0] if finished is not None else None, at, opens, level)
        if not trials and not any(list(domain())):
            support = p4long.LAYOUT.total_symbols*16+128
            if all(len(z) >= placement[1]+support for placement in placements):
                # A full but unusable body cannot validate the prefix's
                # provisional placement. Weak usable observations still go
                # through the exact engine, irrespective of coherence.
                entry.update(obs=None, coherence=coherence)
            else:
                entry['complete'] = False
            return entry.get('obs'), coherence
        entry.update(start=start, base_origin=base_origin, cfo=cfo, coherence=coherence)
        obs = replace(entry['obs'], duration_s=3.282, extent_s=3.282,
                      cfo_hz=cfo, coherence=coherence, lattice=coherence,
                      placed=coherence >= .45)
        entry['obs'] = obs
        job = self._start_long((predicted, self.clock.cfo_hz, 'normal'),
                               domain if trials else members, obs, trials=trials)
        # A reply gap beyond the fitted samples cannot spoil a resumed trial.
        job['support_end'] = origin+len(audio)
        job['tail_s'] = monotonic()-started
        decoded = self._advance_long(job)
        if decoded is None:
            entry['obs'] = job['obs']
        if decoded is not None:
            if job.get('selected_member') is not None and member_placements:
                selected = member_placements[job['selected_member']]
                decoded = replace(decoded, cfo_hz=selected[2], coherence=selected[0])
                job['obs'] = decoded
            entry['obs'] = decoded
        return entry['obs'], coherence

    @p4prepare.reader
    def prepare_long(self, audio, origin):
        if self.clock is None or self.clock.expects != Expect.PACKET:
            return None
        predicted, cfo, fs = self.clock.next_due, self.clock.cfo_hz, self.fs
        self._prune_long_preparation(predicted)
        key = (predicted, cfo)
        if key in self._long_prepared:
            return self._long_prepared[key]
        if origin+len(audio) < predicted+round(p4oracle.LONG_PREFIX_S*fs):
            self._preparation_status('long', 'retryable', 'incomplete', predicted)
            return None
        if predicted-origin < round(.035*fs):
            self._preparation_status('long', 'retryable', 'pre-roll', predicted)
            return None
        if any(a < predicted+round(p4oracle.LONG_PREFIX_S*fs) and b > predicted-round(.035*fs)
               for a, b in self.capture_gaps):
            self._preparation_status('long', 'retryable', 'capture-gap', predicted)
            return None
        if self.sf8_prepared():
            self._preparation_status('long', 'skipped', 'sf8-prefix', predicted)
            return None
        if not self._frontend_fits('sf16'):
            self._preparation_status('long', 'skipped', 'budget', predicted)
            return None
        started = monotonic()
        head = self._long_head()
        if head is not None:
            head = dict(head, lo=head['lo']-origin, end=head['end']-origin) if 'spread' in head else None
        prepared = p4oracle.prepare_despread_long(audio, fs, (predicted-origin)/fs, cfo, head=head)
        if prepared is None:
            return None
        prepared.update(lo=prepared['lo']+origin, onset=predicted,
                        generation=self._long_generation)
        self._long_prepared[key] = prepared
        self._measured_frontend('sf16', monotonic()-started)
        self._preparation_status('long', 'prepared', 'prefix', predicted,
            prefix_ms=1000*(monotonic()-started))
        return prepared

    def _sf16_trials(self, differential, at):
        length = p4robustrx.SYMBOLS
        fits = range(18, min(25, 0 if differential is None else len(differential)-length+1))
        if not fits:
            return ()
        header = p4robustrx.read_header(differential, fits)
        if header.clear and header.name == 4:
            return ()
        step = 16*self.fs/p4rx.CHIP_RATE
        start, starts = header.start, (header.start,)
        if not header.clear:
            starts = fits
            nearest = (self._long_copies['sf16'].nearest_raster(at, step)
                       if 'sf16' in self._long_copies else None)
            start = nearest if nearest in starts else start
        opens = header.clear and header.name != 'RQ'
        run = self._long_run('sf16', p4combine.Copy(
            at+round(start*step), differential[start:start+length], opens=opens,
            level=header.name if opens else None),
            lambda sl: p4robustrx.field_members(differential[start:start+length], (sl,)))
        level = p4combine.level(run)
        levels = (2, 3) if level is None else (level,)
        return self._robust_trials(run, levels, str(start), tuple(
            m for k in starts for m in p4robustrx.field_members(
                differential[k:k+length], levels, label=str(k))))

    @staticmethod
    def _robust_trials(run, levels, label, single, order=p4robustrx._SYMBOL_ORDER):
        if len(run) == 1:
            return (p4combine.Trial(single),)
        own = p4robustrx.field_members(run[-1].symbols, levels, order, label=label)
        total = p4robustrx.field_members(np.sum([copy.symbols for copy in run], axis=0),
                                         levels, order, label=label)
        return p4combine.Trial(total, own, len(run)), p4combine.Trial(single)

    def _long(self, audio, origin, *, placed=False, partial=False, alias=False,
              fallback=False):
        if placed:
            return self._normal_long(audio, origin, partial=partial, alias=alias)
        predicted, cfo, fs = self.clock.next_due, self.clock.cfo_hz, self.fs
        self._robust_long_cache = {k: v for k, v in self._robust_long_cache.items() if k[0] >= predicted-6*fs}
        key = (predicted, cfo)
        if key not in self._robust_long_cache:
            key = next((k for k, v in self._robust_long_cache.items() if v['obs'] is None
                and k[1] == cfo and abs(k[0]-predicted) < round(.035*fs)), key)
        entry = self._robust_long_cache.get(key)
        end = origin+len(audio)
        # The early locked horizon is sufficient for start20. Later support
        # must restore starts21..24 rather than freeze a truncated domain.
        count = 373 if end >= predicted+round(3.330*fs) else 369
        job = self._long_jobs.get((predicted, cfo, 'sf16'))
        retained = job is not None and job['result'] is not None and job['result'].frame is not None
        # A validated late result is already retained, even though publication
        # left obs empty. Padding that same copy cannot buy another grant.
        if entry is not None and (retained or entry['obs'] is not None
                or not (fallback and entry.get('splice_failed'))
                and (entry['end'] >= key[0]+round(3.355*fs) or end <= entry['end'])):
            return entry['obs'], entry['coherence']
        started = monotonic()
        prepared = self._long_prepared.get((predicted, cfo))
        reason = 'unprepared'
        diagnostics = {}
        split = prepared is not None and not (fallback and entry is not None
                                              and entry.get('splice_failed'))
        if split:
            coherence, symbols, first, reason = p4oracle.finish_despread_long(
                audio, fs, dict(prepared, lo=prepared['lo']-origin, onset=predicted-origin),
                diagnostics=diagnostics, count=count)
        else:
            coherence, symbols, first = p4oracle.placed_despread(
                audio, fs, (predicted-origin)/fs, cfo, count=count, diagnostics=diagnostics)
        placed_at = monotonic()
        obs = None
        members = (() if symbols is None or first is None else
                   p4robustrx.build_members(symbols))
        if members and first is not None:
            candidate = Observation(Kind.LONG, fs, origin, first, origin+first,
                count/112.5, cfo, coherence, placed=True, provisional=True,
                extent_s=count/112.5, form='robust-long')
            job = self._start_long((predicted, cfo, 'sf16'), members, candidate,
                                   trials=self._sf16_trials(diagnostics.get('differential'),
                                                            origin+first),
                                   replace_members=(not split or entry is not None
                                       and count > entry.get('count', 369)))
            obs = self._advance_long(job)
        self.live_events.append(dict(event='long decode', at=predicted, coherence=coherence,
            symbols=0 if symbols is None else len(symbols), crc_valid=obs is not None,
            elapsed_ms=1000*(monotonic()-started), preparation=reason,
            overlap_correlation=diagnostics.get('overlap_correlation'),
            tail_ms=1000*(placed_at-started) if split else None,
            decode_ms=1000*(monotonic()-placed_at)))
        cached = dict(obs=obs, coherence=coherence, end=end, count=count,
            splice_failed=split and (reason in ('overlap', 'incomplete') or obs is None))
        self._robust_long_cache[key] = cached
        if obs is not None:
            self._robust_long_cache[(obs.stream_sample, cfo)] = cached
        return obs, coherence

    def _long_header(self, z, start, cfo, at):
        header = self._normal_header(z, int(start), cfo)
        if not header['score']:
            return None
        self._log_header(header, at)
        return self._header_name(header)

    def _log_header(self, header, at):
        a, rq = header['a'], header['rq']
        self.live_events.append(dict(event='long-header', at=at,
            a=a, rq=rq, header='rq' if rq > a else 'new',
            speedlevel_hint=None if rq > a else header['level']))

    @staticmethod
    def _header_name(header):
        """'new' or 'rq' when one header clearly leads the other."""
        lead = header['rq']-header['a']
        return None if abs(lead) < LONG_HEADER_LEAD else 'rq' if lead > 0 else 'new'

    @p4prepare.reader
    def prepare_long_head(self, audio, origin, *, prefer_spread=False):
        """Convert and filter what has arrived of a long, so that only the rest
        is left to do when `prepare_sf8` runs in front of the key."""
        if self.clock is None or self.clock.expects != Expect.PACKET:
            return
        predicted, fs, cfo = self.clock.next_due, self.fs, self.clock.cfo_hz
        self._prune_long_preparation(predicted)
        key, end = (predicted, cfo), predicted-origin+round(p4oracle.LONG_HEAD_S*fs)
        if (key in self._long_heads or len(audio) < end
                or any(a < origin+end and b > predicted for a, b in self.capture_gaps)):
            return
        started = monotonic()
        form = self._long_form(audio, origin)
        if form == 'sf16' or (prefer_spread and form is None
                               and self._long_named != (predicted, 'sf8') and self._long_hint != 'sf8'):
            head = p4oracle.begin_despread_long(audio, fs, (predicted-origin)/fs, cfo)
        else:
            head = self._convert_long_head(audio, origin, end)
        if head is not None:
            self._long_heads[key] = dict(head, lo=head['lo']+origin, end=origin+end,
                                         generation=self._long_generation)
            spread, seconds = 'spread' in head, monotonic()-started
            self._long_head_s[spread] = min(seconds, self._long_head_s.get(spread, seconds))
            self._preparation_status('long', 'started', form or 'unnamed', predicted,
                                     elapsed_ms=1000*(monotonic()-started))

    def _convert_long_head(self, audio, origin, end):
        lo = self.clock.next_due-origin-round(.100*self.fs)
        if lo < 0:
            return None
        z = p4rx.audio_to_baseband(np.asarray(audio)[lo:end], self.fs)
        entry = self._unprepared_normal_long(origin+lo)
        rows = {} if entry is None else {
            cfo: (placement, matched, fitted) for cfo, placement, matched, fitted
            in self._normal_long_rows(z, entry, origin+lo, trainings=20)}
        # At +2.9 s all 193 placements have 580 symbols before the
        # overlap. Accumulate their energies now, without choosing a start.
        grid = None if entry is not None else p4rx.sf8_grid(
            z, self.clock.cfo_hz, 8000+np.arange(-96, 97), 580)
        return dict(lo=lo, z=z, rows=rows, grid=grid)

    def _long_head(self):
        """This slot's prepared head, if nothing since has spoiled it."""
        head = self._long_heads.get((self.clock.next_due, self.clock.cfo_hz))
        if (head is None or head['generation'] != self._long_generation
                or any(a < head['end'] and b > self.clock.next_due for a, b in self.capture_gaps)):
            return None
        return head

    def _long_prefix_baseband(self, chunk, begin):
        """A slot's audio from `begin` on as baseband, and the filtered rows its
        head left with where they stop being good."""
        fs, head = self.fs, self._long_head()
        if head is not None and head['lo'] == begin and 'rows' in head:
            start = head['end']-round(p4oracle.LONG_HEAD_OVERLAP_S*fs)-begin
            offset, off_grid = divmod(start*p4rx.SAMPLE_RATE, fs)
            joined = None if off_grid else p4rx.splice_baseband(head['z'], chunk[start:], fs, offset)
            if joined is not None:
                return joined[0], (head['rows'], joined[1]), head.get('grid')
        return p4rx.audio_to_baseband(chunk, fs), None, None

    @p4prepare.reader
    def prepare_sf8(self, audio, origin):
        if self.clock is None or self.clock.expects != Expect.PACKET:
            return None
        observed = self._prepare_sf8(audio, origin)
        self._prepare_normal_long_window(audio, origin)
        return observed

    def _prepare_sf8(self, audio, origin):
        predicted, fs, cfo = self.clock.next_due, self.fs, self.clock.cfo_hz
        self._prune_long_preparation(predicted)
        key = (predicted, cfo)
        if not self._sf8_allowed():
            self._preparation_status('sf8', 'skipped', 'sf16-hint', predicted)
            return None
        entry = self._sf8_prepared.get(key)
        if entry is not None and not isinstance(entry, PreparationFailure):
            return entry if entry.coherence >= .40 else None
        if origin + len(audio) < predicted + round(p4oracle.LONG_PREFIX_S*fs):
            self._preparation_status('sf8', 'retryable', 'incomplete', predicted)
            return None
        begin = predicted-origin-round(.100*fs)
        if begin < 0:
            self._preparation_status('sf8', 'retryable', 'pre-roll', predicted)
            return None
        # The pre-roll may hold the tail of our own answer word, which ends
        # before the long starts; only a gap inside the long spoils it.
        if any(a < predicted+round(p4oracle.LONG_PREFIX_S*fs) and b > predicted
               for a, b in self.capture_gaps):
            self._preparation_status('sf8', 'retryable', 'capture-gap', predicted)
            return None
        chunk = np.asarray(audio)[begin:predicted-origin+round(p4oracle.LONG_PREFIX_S*fs)]
        fingerprint = blake2b(np.ascontiguousarray(chunk).view(np.uint8), digest_size=16).digest()
        if isinstance(entry, PreparationFailure):
            if (entry.generation == self._long_generation and
                    entry.support_begin == origin+begin and
                    entry.support_end == predicted+round(p4oracle.LONG_PREFIX_S*fs) and
                    entry.input_hash == fingerprint):
                return None
            del self._sf8_prepared[key]
        def decided(reason):
            # Without this the slot's read would run the whole SF8 frontend.
            self._sf8_prepared[key] = PreparationFailure(reason,
                self._long_generation, origin+begin, predicted+round(p4oracle.LONG_PREFIX_S*fs), fingerprint)
            self._preparation_status('sf8', 'skipped', reason, predicted)

        form = self._long_form(audio, origin)
        if form == 'sf16':
            # An SF8 field despreads as SF16 to under the knee.
            spread = self.prepare_long(audio, origin)
            if (spread is not None and
                    p4oracle.long_prefix_coherence(spread) >= p4oracle.ROBUST_FRACTION_KNEE):
                return decided('sf16-prefix')
        normal = self._unprepared_normal_long(origin+begin) is not None
        if not self._frontend_fits('normal' if normal else 'sf8'):
            self._preparation_status('sf8', 'skipped', 'budget', predicted)
            return None
        started = monotonic()
        z, filtered, grid = self._long_prefix_baseband(chunk, origin+begin)
        if normal:
            self._prepare_normal_long(z, origin+begin, filtered)
            self._measured_frontend('normal', monotonic()-started)
        if form == 'normal':
            return decided('normal-header')
        if normal and not self._frontend_fits('sf8'):
            self._preparation_status('sf8', 'skipped', 'budget', predicted)
            return None
        placing = monotonic()
        try:
            prefix = (grid, filtered[1]) if grid is not None else None
            observed = self._place_sf8(z, cfo, 680, prefix)
        except ValueError:
            self._sf8_prepared[key] = PreparationFailure('recovery-error',
                self._long_generation, origin+begin, predicted+round(p4oracle.LONG_PREFIX_S*fs), fingerprint)
            self._preparation_status('sf8', 'negative', 'recovery-error', predicted)
            return None
        power = self._sf8_rf_power(z, observed)
        energy = self._sf8_energy_present(power)
        if not energy:
            self._sf8_prepared[key] = PreparationFailure('energy',
                self._long_generation, origin+begin, predicted+round(p4oracle.LONG_PREFIX_S*fs),
                fingerprint,
                coherence=observed.coherence)
            self._preparation_status('sf8', 'negative', 'energy', predicted,
                coherence=observed.coherence, elapsed_ms=1000*(monotonic()-started))
            return None
        self._measured_frontend('sf8', monotonic()-(placing if normal else started))
        self._preparation_status('sf8', 'prepared', 'prefix', predicted,
            coherence=observed.coherence, energy=energy,
            elapsed_ms=1000*(monotonic()-started))
        self._sf8_prepared[key] = observed
        self._sf8_rf_references[key] = power[1]
        if (self._long_hint == 'sf16' or observed.coherence < .40) and not self.has_normal_long(predicted):
            self.prepare_long(audio, origin)
        return observed if observed.coherence >= .40 else None

    @staticmethod
    def _sf8_rf_power(z, observed):
        start = observed.reference_start + 8*16
        end = observed.reference_start + (len(observed.symbols)*8-1)*16 + len(p4rx.RRC_TAPS)
        if end > len(z):
            return np.empty(0), 0.
        samples = np.abs(z[start:end])**2
        blocks = samples[:samples.size//128*128].reshape(-1, 128).mean(axis=1)
        if not blocks.size:
            return blocks, 0.
        # A short surviving head must not let the majority post-cut noise set
        # the reference. A small upper-envelope contribution still permits
        # the deep fades present in complete recorded bodies.
        return blocks, max(float(np.median(blocks)), .1*float(np.percentile(blocks, 99)))

    @staticmethod
    def _sf8_presence_baseband(audio, fs, length):
        # The decoder retains its original observations. Only the physical
        # presence check gets a quiet extension, preventing the strong start
        # of a short Hilbert window wrapping into its final support samples.
        padded = np.pad(np.asarray(audio), (0, round(4096*fs/48000)))
        return p4rx.audio_to_baseband(padded, fs)[:length]

    @staticmethod
    def _sf8_energy_present(power, rf_reference: float | None = None):
        # Integrate a full spread symbol. Instantaneous RF zero crossings and
        # a preamble noise estimate cannot reject an AGC/faded complete body.
        blocks, reference = power
        if not blocks.size:
            return False
        if rf_reference is not None:
            # The tail may mostly contain post-cut noise. Its own median must
            # not erase the physical energy reference established by the body.
            reference = max(reference, rf_reference)
        floor = .0005*reference
        return bool(floor > 0 and np.all(blocks >= floor))

    @staticmethod
    def _sf8_present(body, tail):
        reference_power = np.mean(abs(body.symbols[256:512])**2)
        if not P4Receiver._sf8_reaches_end(body, tail):
            return False
        power = np.abs(np.concatenate((body.symbols[:672], tail.symbols[-25:])))**2
        coherence = np.concatenate((body.symbol_coherence[:672],
                                    tail.symbol_coherence[-25:]))
        window = np.ones(4)/4
        return (np.min(np.convolve(power[1:], window, 'valid')) >= .15*reference_power
                and np.min(np.convolve(coherence[1:], window, 'valid')) >= .12
                and np.mean(coherence[-2:]) >= .15
                and coherence[-1] >= .10)

    @staticmethod
    def _sf8_reaches_end(body, tail):
        """Whether the field's last despread symbols keep its power: a field
        cut short under noise does not (onair-1002-2154 cut at 3.250 s)."""
        reference_power = np.mean(abs(body.symbols[256:512])**2)
        power = np.abs(tail.symbols[-2:])**2
        return bool(reference_power > 1e-30 and np.mean(power) >= .15*reference_power
                    and power[-1] >= .10*reference_power)

    @staticmethod
    def _sf8_tail_present(z, observed, rf_reference: float | None = None, *, reference_start=None,
                          lead=0.):
        start = observed.reference_start
        if reference_start is not None:
            # A prefix projection can lead the physical chip clock under ISI.
            # That phase fit cannot shorten the support owed by the original
            # packet onset and turn a truncated last chip into a complete body.
            start = max(start, reference_start)
        end = start+(len(observed.symbols)*8-1)*16+len(p4rx.RRC_TAPS)
        if end > len(z):
            return False
        power = abs(z[max(0, end-25*128):end])**2
        # A faded tail can be below the preamble noise estimate. Detect loss
        # of its final support against the local envelope instead.
        reference = float(np.median(power))
        floor = max(.004*reference, min(.01*reference, .08*float(np.mean(power[-8:]))))
        # The last samples are the matched filter's skirt, 45 dB below the
        # packet on a clean path. Behind a whole last chip only the noise
        # heard ahead of the packet can tell that skirt from a cut.
        if lead > 0 and len(power) >= 64 and np.mean(power[-64:-48]) >= .02*reference:
            floor = min(floor, .1*lead)
        whole = (P4Receiver._sf8_rf_power(z, observed)[1]
                 if rf_reference is None else rf_reference)
        floor = max(floor, .00001*whole)
        return bool(len(power) >= 8 and np.mean(power[-2:]) >= floor)

    def _sf8_onset(self, placed):
        return self.clock.next_due+round((placed.reference_start-8000)*self.fs/28800)

    def _sf8_lead_power(self, audio, onset):
        """Mean power of the 70 ms closing 10 ms before a placed packet."""
        begin, end = onset-round(.080*self.fs), onset-round(.010*self.fs)
        if begin < 0:
            return 0.
        z = self._sf8_presence_baseband(np.asarray(audio)[begin:end], self.fs, 1800)
        return float(np.mean(abs(z)**2))

    def _sf8_long(self, audio, origin, *, work=None):
        predicted, fs, cfo = self.clock.next_due, self.fs, self.clock.cfo_hz
        if not self._sf8_allowed():
            return None
        if origin + len(audio) < predicted + round(3.280*fs):
            return None
        key = (predicted, cfo)
        self._sf8_heard = {k: v for k, v in self._sf8_heard.items() if k[0] >= predicted-6*fs}
        if key in self._sf8_cache:
            return self._sf8_cache[key]
        if work is not None and not work.admits('long'):
            return None
        started = monotonic()
        prepared = self._sf8_prepared.get(key)
        if prepared is not None:
            self._sf8_heard[key] = prepared.coherence or 0.
        if isinstance(prepared, PreparationFailure):
            return None
        if prepared is not None:
            begin = predicted-origin+round(3.000*fs)
            raw = np.asarray(audio)[begin:]
            tail = p4rx.audio_to_baseband(raw, fs)
            presence = self._sf8_presence_baseband(raw, fs, len(tail))
            try:
                last = self._recover_sf8(
                    tail, reference_start=4736+prepared.reference_start-8000,
                    spread_factor=8, data_symbols=24, timing_offsets=(0,),
                    cfo_hz=(cfo,))
            except ValueError:
                return None
            phase = np.vdot(last.symbols[:9], prepared.symbols[672:681])
            energy = np.linalg.norm(last.symbols[:9])*np.linalg.norm(prepared.symbols[672:681])
            if abs(phase) < .90*max(energy, 1e-30):
                return None
            symbols = np.concatenate((prepared.symbols[:672],
                                      last.symbols*phase/abs(phase)))
            coherence = prepared.coherence
            field, header = p4sf8rx.field(prepared, last), p4sf8rx.header(prepared)
            rf_reference = self._sf8_rf_references[key]
            energy_complete = self._sf8_energy_present(
                self._sf8_rf_power(presence, last), rf_reference)
            present = self._sf8_present(prepared, last) and energy_complete
            ends = self._sf8_reaches_end(prepared, last)
            complete_tail = self._sf8_tail_present(
                presence, last, rf_reference, reference_start=4736,
                lead=self._sf8_lead_power(audio, self._sf8_onset(prepared)-origin))
        else:
            begin = predicted-origin-round(.100*fs)
            if begin < 0:
                return None
            raw = np.asarray(audio)[begin:]
            z = p4rx.audio_to_baseband(raw, fs)
            presence = self._sf8_presence_baseband(raw, fs, len(z))
            try:
                observed = self._place_sf8(z, cfo, 696)
            except ValueError:
                return None
            coherence, symbols = observed.coherence, observed.symbols
            self._sf8_heard[key] = coherence
            energy_complete = self._sf8_energy_present(self._sf8_rf_power(presence, observed))
            present = self._sf8_present(observed, observed) and energy_complete
            ends = self._sf8_reaches_end(observed, observed)
            field, header = p4sf8rx.field(observed), p4sf8rx.header(observed)
            complete_tail = self._sf8_tail_present(
                presence, observed, reference_start=8000,
                lead=self._sf8_lead_power(audio, self._sf8_onset(observed)-origin))
        if not complete_tail or not energy_complete:
            return None
        placed_at = monotonic()
        obs = Observation(Kind.LONG, fs, origin, predicted-origin, predicted,
                          3.280, cfo, coherence, provisional=True, placed=True,
                          extent_s=3.280, sf8=True, speedlevel='SL4-long',
                          form='robust-long/SL4')
        members = p4sf8rx.build_members(symbols)
        run = self._long_run('sf8', p4combine.Copy(
            predicted, field, opens=header.clear and header.name != 'RQ'),
            lambda sl: p4robustrx.field_members(field, (sl,), p4sf8rx.ORDER))
        job = self._start_long((predicted, cfo, 'sf8'), members, obs, trials=self._robust_trials(
            run, (4,), '', p4robustrx.field_members(field, (4,), p4sf8rx.ORDER), p4sf8rx.ORDER))
        decoded = self._advance_long(job)
        result = job['result']
        timely = (self._long_relaxed_deadline is None
                  and (job['limits'] is None or job['limits'].publishable()))
        if self.sf8_deadline is not None:
            timely = timely and monotonic()+.005 <= self.sf8_deadline(predicted)
        # Complete physical presence is independently useful to liveness. A CRC
        # found after publication remains retained in the engine, never on obs.
        placed = (decoded if decoded is not None else job['obs']
                  if coherence >= SF8_PRESENCE_KNEE and ends else
                  replace(job['obs'], placed=False)
                  if coherence >= SF8_COPY_KNEE and ends else None)
        self.live_events.append(dict(event='sf8-long', at=predicted,
            coherence=coherence, presence_rank=bool(present),
            crc_valid=bool(decoded is not None or result is not None and result.frame is not None),
            timely=bool(timely),
            placement_ms=1000*(placed_at-started), decode_ms=1000*(monotonic()-placed_at)))
        self._sf8_cache = {k: v for k, v in self._sf8_cache.items() if k[0] >= predicted-6*fs}
        self._sf8_cache[key] = placed
        return placed

    def _swept(self, onset):
        """Whether this onset was placed by the sweep, not by a marker."""
        return self.clock is not None and any(
            k in self._chirp_sweeps and header is not None
            and header[0] == onset and k[1] == self.clock.cfo_hz
            for k, header in self._chirp_headers.items())

    def _chirp_horizon(self, onset):
        """Samples after the onset by which every timing phase has been read."""
        late = max(SWEEP_OFFSETS_S) if self._swept(onset) else 0.
        return round((p4chirp.PACKET_S+late)*self.fs)

    def has_chirp_header(self, onset):
        """Whether a retained marker places this onset at the current carrier."""
        return self.clock is not None and any(
            header is not None and header[0] == onset and key[1] == self.clock.cfo_hz
            for key, header in self._chirp_headers.items())

    def _reject_chirp_header(self, onset):
        """An unread provisional marker cannot retain a new peer cadence."""
        if self.clock is None:
            return
        for key, header in list(self._chirp_headers.items()):
            if header is None or header[0] != onset or key[1] != self.clock.cfo_hz:
                continue
            previous = self._chirp_prior_cycles.pop(key, None)
            self._chirp_headers[key] = None
            if (previous is not None and previous[0] is self.clock
                    and previous[1] == self._train_generation
                    and abs(self.clock.next_due-onset) < self.fs//10
                    and not any(o.frame is not None and not o.provisional
                                and abs(o.stream_sample-onset) < self.fs//10
                                for o in self.observations)):
                self.clock.cycle_s = previous[2]
                if self.peer_watch is not None and self.clock is self.peer_watch.clock:
                    self.peer_watch.acquired_raster = onset, round(previous[2]*self.fs)
                self.live_events.append(dict(event='chirp header unread', at=onset,
                                             restored_cycle_s=previous[2]))

    def _chirp(self, audio, origin, onset, by=None):
        fs = self.fs
        self._chirp_shed = False
        first = onset-origin
        if first < 0 or len(audio)-first < round(p4chirp.PACKET_S*fs):
            return None
        key = (onset, self.clock.cfo_hz)
        self._chirp_cache = {k: v for k, v in self._chirp_cache.items()
                             if k[0] >= onset-6*fs}
        self._chirp_tried = {k: v for k, v in self._chirp_tried.items() if k in self._chirp_cache}
        if key not in self._chirp_cache:
            started = monotonic()
            self._chirp_cache[key] = p4chirprx.decode_packet(
                audio, fs=fs, start_sample=first, frequency_offset=key[1])
            self._chirp_decode_s = max(self._chirp_decode_s, monotonic()-started)
        if self._chirp_cache[key] is None and self._swept(onset):
            # Sweep timing is periodic by one symbol. Try the nearest
            # predicted phase first; CRC, never the weak marker, admits it.
            # A later phase is tried once its whole packet is in: K4MSU 80 m
            # 12-10 277.253 read at 3.3075 s only at +0 and -15 ms, and its
            # 0x41 offer decodes at +15 ms.
            tried = self._chirp_tried.setdefault(key, set())
            for offset in SWEEP_OFFSETS_S:
                candidate = first+round(offset*fs)
                if (offset in tried or candidate < 0
                        or len(audio)-candidate < round(p4chirp.PACKET_S*fs)):
                    continue
                if by is not None and monotonic()+self._chirp_decode_s >= by:
                    # The answer's decision comes first; the phase is tried
                    # by the read after the key.
                    self._chirp_shed = True
                    break
                tried.add(offset)
                recovered = p4chirprx.decode_packet(audio, fs=fs,
                    start_sample=candidate, frequency_offset=key[1], sweep_verified=True)
                if recovered is not None:
                    self._chirp_cache[key] = recovered
                    self.live_events.append(dict(event='chirp sweep recovered', at=onset,
                        status=recovered.frame.status.byte, header_score=recovered.header_score,
                        timing_offset_s=offset))
                    break
        reception = self._chirp_cache[key]
        if reception is not None:
            return Observation(Kind.CHIRP, fs, origin, first, onset,
                               p4chirp.PACKET_S, key[1], 0., frame=reception.frame, form='chirp')
        return None

    @p4prepare.reader
    def read_chirp(self, audio, origin, *, onset, within=None):
        """Register an acquired chirp; None means unread, [] an already registered frame."""
        if onset < origin or not self.has_chirp_header(onset):
            return None
        started = monotonic()
        obs = self._chirp(audio, origin, onset, None if within is None else monotonic()+within)
        self.packet_read = dict(at=onset, decoder='chirp',
            elapsed_ms=round(1000*(monotonic()-started), 3),
            reason='decoded' if obs is not None else 'CRC/header unread')
        if obs is None:
            if not self._chirp_shed and origin+len(audio) >= onset+self._chirp_horizon(onset):
                self._reject_chirp_header(onset)
            return None
        result = []
        self._emit(obs, result)
        return result

    def _robust_short(self, audio, origin, onset, partial, *, short_only=False):
        fs = self.fs
        field = p4oracle.robust_at(audio, fs, onset, self.clock.cfo_hz)
        if short_only and field['p4_hdr'] not in ('A', 'B'):
            return None
        knee = p4oracle.coherence_knee(field['p4_walsh_peak'], p4oracle.ROBUST_FRACTION_KNEE)
        self.packet_read = dict(
            at=self.clock.next_due, partial=partial,
            header=field['p4_hdr'], value=field['p4_value'],
            walsh_peak=field['p4_walsh_peak'], coherence=field['coherence'],
            reason=('incomplete' if field['first_chip'] is None else
                    'below-coherence' if field['coherence'] < knee else
                    'no-walsh' if field['p4_value'] is None else 'decoded'))
        if (field['coherence'] >= knee
                and field['p4_value'] is not None
                and field['p4_walsh_peak'] >= p4oracle.ROBUST_BLOCK_KNEE):
            first = field['first_chip']
            short = Observation(
                Kind.SHORT, fs, origin, first, origin+first,
                p4robusttx.SHORT_SYMBOLS/112.5, self.clock.cfo_hz,
                field['coherence'],
                provisional=partial and field['p4_hdr'] not in ('A', 'B'),
                header=field['p4_hdr'],
                value=field['p4_value'], walsh_peak=field['p4_walsh_peak'], placed=True, form='robust-short')
            if partial and not short.provisional:
                self._early_short = short
            return short

    def _packet(self, audio, origin, partial=False, *, work=None, long_fallback=False):
        if work is not None and not work.admits('packet'):
            return None
        fs = self.fs
        self._normal_baseband = None
        context, context_origin = audio, origin
        long_coherence = None
        sf8_candidate, sf8_tried = None, False
        chirp_prefix_available = True
        normal_head = None
        probes_from = None
        if self.clock and self.clock.expects == Expect.PACKET:
            begin = max(0, self.clock.next_due-round(.5*fs)-origin)
            end = max(0, self.clock.next_due+round(3.355*fs)-origin)
            audio = np.asarray(audio)[begin:end]
            origin += begin
        predicted = self._packet_prediction(audio, origin) if self.clock else None
        onset = (predicted - origin) / fs if self.clock else None
        if self.clock and self.clock.expects == Expect.PACKET:
            cached = next((entry['obs'] for entry in self._long_jobs.values()
                if entry['obs'].frame is not None
                and entry['obs'].cfo_hz == self.clock.cfo_hz
                and abs(entry['obs'].stream_sample-self.clock.next_due) < fs//20), None)
            if cached is not None:
                return cached
            # A robust short complete on the early read already moved the
            # raster to its first chip; reading it again there misses the
            # early read's prepared despread and only finds the same short.
            early = self._early_short
            if (early is not None and abs(early.stream_sample-self.clock.next_due) < fs//20
                    and any(o is early for o in self.observations)):
                return early
            complete_long = not partial and origin+len(audio) >= self.clock.next_due+round(3.280*fs)
            if complete_long and self._long_relaxed_deadline is None:
                key = (self._long_generation, self.clock.next_due, self.clock.cfo_hz)
                saved = self._long_inputs.get(key)
                end = origin+len(audio)
                if saved is None or end > saved['end']:
                    self._long_inputs = {k: v for k, v in self._long_inputs.items()
                                         if k[0] == self._long_generation and k[1] >= key[1]-6*fs}
                    frozen = np.frombuffer(np.ascontiguousarray(audio).tobytes(), dtype=audio.dtype)
                    self._long_inputs[key] = dict(audio=frozen, origin=origin,
                        end=end, clock=replace(self.clock), generation=self._long_generation, tried=False)
            if complete_long and self._long_work_expired(self.clock.next_due):
                decoded = next((entry['obs'] for entry in self._long_jobs.values()
                    if entry['obs'].frame is not None
                    and abs(entry['obs'].stream_sample-self.clock.next_due) < fs//20), None)
                if decoded is not None:
                    return decoded
            # A LONG work cutoff only stops new work for that family. Short,
            # chirp and ordinary normal readers keep their own admission and
            # publication rules; SF8's extra key-wait reserve does not own them.
            if (self.clock.cycle_s == self.timing.period(Kind.LONG)
                    and (partial or self.has_normal_long(self.clock.next_due))
                    and not self._long_work_expired(self.clock.next_due)):
                normal, _ = self._normal_long(audio, origin, partial=partial, alias=True)
                if normal is not None and (partial or normal.frame is not None):
                    return normal
            sf8_allowed = (self._sf8_allowed()
                           and not self._long_work_expired(self.clock.next_due, sf8=True))
            if (not partial and
                    sf8_allowed and self._long_hint != 'sf16' and self._sf8_first() and
                    not self._long_work_expired(self.clock.next_due, sf8=True,
                        reserve_s=self._long_frontend_seconds(sf8=True)) and
                    origin+len(audio) >= self.clock.next_due+round(3.280*fs)):
                sf8_candidate = self._sf8_long(audio, origin, work=work)
                sf8_tried = True
                if sf8_candidate is not None and sf8_candidate.frame is not None:
                    return sf8_candidate
            normal_next = False
            if self.clock.cycle_s == self.timing.cycle_s and self._normal_eligible():
                # K4SPB 1117 28.516: the robust and chirp probes spent the
                # normal's decode allowance on a slot a normal answers. Decode
                # it first; only its CRC outranks them, since a weak robust
                # short (2031 64.754) can place as a normal.
                normal_head = p4oracle.placed_despread(audio, fs, onset, self.clock.cfo_hz)[0]
                if normal_head < p4oracle.ROBUST_FRACTION_KNEE:
                    # Behind a decoded normal the decode may run up to the
                    # key's commit, and no robust header is read: WS8EOC-40
                    # 12-12 14:28Z spent 35 ms on one before every answer.
                    normal_next = self._normal_follows()
                    self.probes_pending = not normal_next
                    try:
                        early_normal = self._normal(audio, origin, predicted=predicted)
                    finally:
                        self.probes_pending = False
                    if early_normal is not None and early_normal.frame is not None:
                        return early_normal
            if not normal_next:
                probes_from = monotonic() if partial else None
                short = self._robust_short(audio, origin, onset, partial)
                if short is not None:
                    return short
            if (not partial
                    and origin+len(audio)-self.clock.next_due >= round(3.28*fs)
                    ):
                if (not sf8_tried and sf8_allowed
                        and not self._long_work_expired(self.clock.next_due, sf8=True,
                            reserve_s=self._long_frontend_seconds(sf8=True))
                        and (self.clock.cycle_s == self.timing.period(Kind.LONG) or
                        self.sf8_prepared()) and not self._long_prepared.get(
                            (self.clock.next_due, self.clock.cfo_hz))):
                    sf8_candidate = self._sf8_long(audio, origin, work=work)
                    if sf8_candidate is not None and sf8_candidate.frame is not None:
                        return sf8_candidate
                if not self._long_work_expired(self.clock.next_due,
                        reserve_s=self._long_frontend_seconds(fallback=long_fallback)):
                    long, long_coherence = self._long(audio, origin, fallback=long_fallback)
                    if long is not None:
                        return long
                if (not sf8_tried and sf8_allowed
                        and not self._long_work_expired(self.clock.next_due, sf8=True,
                            reserve_s=self._long_frontend_seconds(sf8=True))):
                    sf8_candidate = self._sf8_long(audio, origin, work=work)
                    sf8_tried = True
                    if sf8_candidate is not None and sf8_candidate.frame is not None:
                        return sf8_candidate
                if (self.clock.cycle_s == self.timing.period(Kind.LONG)
                        and not self._long_work_expired(self.clock.next_due, reserve_s=.030)):
                    # This is a new alias placement frontend after the spread
                    # search, not a free poll. Its measured negative search
                    # takes 20 ms; retain the 30 ms frontend admission reserve.
                    normal, _ = self._normal_long(audio, origin, alias=True)
                    if normal is not None:
                        return normal
            if (not partial
                    and origin+len(audio) >= self.clock.next_due+round(3.306*fs)
                    and not any(
                        abs(key[0]-self.clock.next_due) < fs//20
                        and (entry['obs'].frame is not None
                             or entry.get('result') is not None
                             and entry['result'].frame is not None)
                        for key, entry in self._long_jobs.items())):
                # A completed unread slot retires the old ranking hint. SF8
                # remains eligible independently; a hint is never a negative
                # cache entry. Late validated work still carries provenance.
                self._long_hint = None
        if (self.chirp and self.expected and self.clock
                and self.clock.expects == Expect.PACKET):
            nominal = self.clock.next_due-origin
            header_key = (self.clock.next_due, self.clock.cfo_hz)
            if nominal >= 0 and len(audio)-nominal >= round(.235*fs):
                self._chirp_headers = {k: v for k, v in self._chirp_headers.items() if k[0] >= header_key[0]-6*fs}
                self._chirp_prior_cycles = {k: v for k, v in self._chirp_prior_cycles.items()
                                            if k in self._chirp_headers}
                self._chirp_sweeps.intersection_update(self._chirp_headers)
                if header_key not in self._chirp_headers:
                    header = p4chirprx.acquire_header(audio, fs=fs, nominal_sample=nominal,
                                                     frequency_offset=self.clock.cfo_hz)
                    self._chirp_headers[header_key] = None if header is None else (origin+header.start_sample, header.score)
                    if header is not None:
                        self._chirp_prior_cycles[header_key] = (
                            self.clock, self._train_generation, self.clock.cycle_s)
                if (self._chirp_headers[header_key] is None
                        and header_key not in self._chirp_sweeps
                        and len(audio)-nominal >= round(.810*fs)):
                    self._chirp_sweeps.add(header_key)
                    sweep = p4chirprx.acquire_sweep(audio, fs=fs, nominal_sample=nominal,
                                                   frequency_offset=self.clock.cfo_hz)
                    if sweep is not None:
                        self._chirp_headers[header_key] = (origin+sweep.start_sample, sweep.score)
                        self._chirp_prior_cycles[header_key] = (
                            self.clock, self._train_generation, self.clock.cycle_s)
                        self.live_events.append(dict(event='chirp sweep detected',
                            at=origin+sweep.start_sample, coherence=sweep.score,
                            reason='protect receive span; CRC pending'))
            header = self._chirp_headers.get(header_key)
            first = None if header is None else header[0]-origin
            # Prediction and acquired onset have different retention bounds.
            # A cached later onset can survive even when nominal is negative.
            chirp_prefix_available = (nominal >= 0 if first is None else
                                      first >= 0 and len(audio)-first >= round(.200*fs))
            if not chirp_prefix_available:
                first = None
            if first is not None:
                self.clock.cycle_s = self.timing.period(Kind.LONG)
                self._protect_peer_packet(origin+first, Kind.CHIRP)
            if partial and first is not None and len(audio)-first > round(.80*fs):
                return Observation(Kind.CHIRP, fs, origin, first, origin+first,
                                   (len(audio)-first)/fs, self.clock.cfo_hz, 0., provisional=True, form='chirp')
            if not partial and first is not None:
                chirp = self._chirp(audio, origin, origin+first, self._read_by)
                if chirp is not None:
                    return chirp
                if (not self._chirp_shed
                        and origin+len(audio) >= origin+first+round(p4chirp.PACKET_S*fs)):
                    self._reject_chirp_header(origin+first)
        if probes_from is not None:
            self.probe_costs = [*self.probe_costs[-7:], monotonic()-probes_from]
        # A short or an envelope inside a slot that holds a long is worth less
        # than its answer. Reading them costs as much as preparing the long.
        long_slot = (not partial and self.clock is not None
                     and self.clock.expects == Expect.PACKET and self.clock.cycle_s == self.timing.period(Kind.LONG))
        others = not long_slot or self._frontend_fits('others')
        others_from = monotonic()
        if others and self._normal_eligible():
            head = (p4oracle.placed_despread(audio, fs, onset, self.clock.cfo_hz)[0]
                    if normal_head is None else normal_head)
            if head < p4oracle.ROBUST_FRACTION_KNEE:
                # A second call continues the decode, now to the key's own deadline.
                normal = self._normal(audio, origin, predicted=predicted)
                if normal is not None:
                    return normal
                if self.normal_coherence < p4short.NORMAL_ACQUIRE_KNEE or self.clock.cycle_s == self.timing.period(Kind.LONG):
                    if ((work is None or work.admits('long'))
                            and not self._long_work_expired(self.clock.next_due)):
                        long, _ = self._long(audio, origin, placed=True, partial=partial,
                                             alias=self.normal_coherence < p4short.NORMAL_ACQUIRE_KNEE)
                        if long is not None:
                            return long
        # SF8 and SF16 projections overlap. An unread SF8 placement must not
        # suppress the SF16/normal/chirp readers for this same complete body.
        if sf8_candidate is not None and sf8_candidate.placed:
            return sf8_candidate
        candidates = self._bursts(np.asarray(audio), origin) if others else ()
        if self.clock and others:
            head, _, _ = p4oracle.placed_despread(audio, fs, onset, self.clock.cfo_hz)
            if head >= p4oracle.ROBUST_FRACTION_KNEE:
                # A coherent placed head admits a faded envelope. A 6 dB
                # acquisition envelope fragments the recorded k0003 long.
                candidates = self._bursts(
                    np.asarray(audio), origin, knee_db=3.0, bridge_s=0.035
                )
                begin = self.clock.next_due-fs
                if self.clock.expects == Expect.PACKET and context_origin <= begin < origin:
                    end = self.clock.next_due+round(3.355*fs)-context_origin
                    wider = np.asarray(context)[begin-context_origin:end]
                    shift = (begin-origin)/fs
                    candidates += [(start+shift, duration) for start, duration in
                                   self._bursts(wider, begin, knee_db=3., bridge_s=.035)]
        for start, duration in candidates:
            if onset is not None and abs(start - onset) > 0.05:
                if (head >= p4oracle.ROBUST_FRACTION_KNEE
                        and start < onset < start+duration-.80
                        and (partial or start+duration >= len(audio)/fs-.005)):
                    duration -= onset-start
                    start = onset
                else:
                    continue
            piece = np.asarray(audio)[
                max(0, round(start * fs)) : round((start + duration + 0.025) * fs)
            ]
            if len(piece) < 0.15 * fs:
                continue
            if self.clock:
                cfo = self.clock.cfo_hz
                fraction, _, located = p4oracle.placed_despread(audio, fs, start, cfo)
            else:
                fraction, _, cfo = p4oracle.despread(piece[: round(0.24 * fs)], fs)
                located = None
            robust = fraction >= p4oracle.ROBUST_FRACTION_KNEE
            closed = start + duration < len(audio) / fs - 0.005
            kind = None
            header = value = peak = None
            lattice = 0.0
            first = round(start * fs)
            frame = None
            if robust:
                if (self.clock and not closed
                        and start+duration > onset+.85):
                    # A provisional long opens a window before it owns the cadence.
                    self.clock.cycle_s = self.timing.period(Kind.LONG)
                if partial:
                    kind = (
                        Kind.SHORT
                        if closed and duration <= 0.78
                        else (Kind.LONG if duration > 0.80 else None)
                    )
                elif closed and 0.65 <= duration <= 0.85:
                    field = (
                        p4oracle.robust_at(audio, fs, onset, cfo)
                        if self.clock
                        else p4oracle.robust_field(piece, fs, p4robusttx.SHORT_SYMBOLS)
                    )
                    if field.get("first_chip") is not None:
                        first = field["first_chip"]
                    header, value, peak = (
                        field["p4_hdr"],
                        field["p4_value"],
                        field["p4_walsh_peak"],
                    )
                    if header in ("A", "B"):
                        kind = Kind.SHORT
                elif closed and 3.20 <= duration <= 3.35:
                    if (
                        long_coherence if long_coherence is not None else
                        p4oracle.placed_despread(audio, fs, start, cfo, count=369)[0]
                        if self.clock
                        else p4oracle.despread_fraction(piece, fs)
                    ) >= p4oracle.ROBUST_FRACTION_KNEE:
                        kind = Kind.LONG
            elif duration >= 0.69 and p4oracle.occupied_bw(piece, fs) > 1500:
                if partial:
                    kind = (Kind.CHIRP if self.chirp and self.expected and self.clock
                            and self.clock.expects == Expect.PACKET and self.clock.cycle_s == self.timing.period(Kind.LONG)
                            and duration > .80 else Kind.NORMAL)
                    if kind == Kind.CHIRP and not chirp_prefix_available:
                        continue
                elif closed:
                    if kind is None and duration <= 0.9:
                        lattice, training, cfo = p4oracle.training_origin(
                            piece, fs, self.clock.cfo_hz if self.clock else None)
                        if lattice >= 0.33:
                            first += round(
                                (
                                    training
                                    - p4shorttx.HEADER_CHIPS * p4rx.SAMPLES_PER_CHIP
                                )
                                * fs
                                / p4rx.SAMPLE_RATE
                            )
                            kind = Kind.NORMAL
            if kind:
                if partial and located is not None and kind != Kind.LONG:
                    first = located
                elif partial and kind == Kind.LONG and self.clock:
                    # The open envelope can start in noise ahead of the placed head.
                    first = self.clock.next_due-origin
                return Observation(
                    kind,
                    fs,
                    origin,
                    first,
                    origin + first,
                    duration,
                    cfo,
                    fraction,
                    provisional=partial,
                    header=header,
                    value=value,
                    walsh_peak=peak,
                    lattice=lattice,
                    frame=frame,
                    form={Kind.SHORT: 'robust-short', Kind.LONG: 'robust-long',
                          Kind.CHIRP: 'chirp', Kind.NORMAL: 'normal-short'}[kind],
                )
        if long_slot and others:
            self._measured_frontend('others', monotonic()-others_from)
        if not partial and self.clock is not None and self.clock.expects == Expect.PACKET:
            retained = self._long_jobs.get((self.clock.next_due, self.clock.cfo_hz, 'sf16'))
            copy = retained['obs'] if retained is not None else None
            # A complete placed SF16 field can be unread even when its noisy
            # RF envelope never closes cleanly; rows 41/42 need that copy on
            # its own placement, not an envelope onset. The placement is the
            # clock's prediction, so it must not steer a pending break-in, by
            # Y27 or by body, where rows 41/42 do not apply (512b8e8a 174.730
            # moved our raster and lost the 0x42 long at 178.507). An SF8 field despreads there
            # to 0.10-0.19 on the sweep's noise, up to 29 ms off its onset
            # (onair-1002-2154, WS8EOC 11-28 16:49Z 42.258), so one the SF8
            # reader heard is no SF16 copy.
            sf8 = self._sf8_heard.get((self.clock.next_due, self.clock.cfo_hz), 0.)
            if (copy is not None and copy.coherence >= LONG_PRESENCE_KNEE
                    and (copy.coherence >= p4oracle.ROBUST_FRACTION_KNEE
                         or sf8 < SF8_PRESENCE_KNEE)
                    and (self.last_emission is None or self.last_emission.kind == Kind.WORD
                         and self.last_emission.word != 'Y27')
                    and origin+len(audio) >= copy.stream_sample+round(copy.duration_s*fs)
                    and not any(a < copy.stream_sample+round(copy.duration_s*fs)
                                and b > copy.stream_sample for a, b in self.capture_gaps)):
                return copy
        return sf8_candidate

    def _read_peer_normal(self, audio, origin, result):
        grant = self.peer_normal_grant
        def current_grant():
            return (grant is None or self.last_emission is not None
                    and grant == (self.last_emission.stream_sample, self._train_generation))
        if (self.peer_normal_pending and self.hold is not None
                and self.peer_onset is not None and self.clock is not None
                and self.clock.expects == Expect.WORD and current_grant()):
            cycle = round(self.timing.cycle_s*self.fs)
            end = origin + len(audio)
            at = self.peer_onset + ((end-round(.810*self.fs)-self.peer_onset)//cycle)*cycle
            cached = any(abs(key-at) < self.fs//20 for key in self._normal_cache)
            if ((at > self.peer_onset or cached) and at >= origin
                    and (grant is None or at > grant[0])
                    and not any(left < at+round(.805*self.fs) and right > at
                                for left, right in self.capture_gaps)
                    and not any(em.stream_sample < at+round(.805*self.fs)
                                and em.stream_sample+round(em.duration_s*self.fs) > at
                                for em in self.emissions)):
                # Side-raster progress must not delay the independent answer slot.
                deadline = self.normal_deadline(at) if self.normal_deadline else None
                if grant is not None and deadline is not None and monotonic() >= deadline:
                    return
                waiting, coherence = self.normal_waiting, self.normal_coherence
                try:
                    normal = self._normal(audio, origin, predicted=at)
                finally:
                    self.normal_waiting, self.normal_coherence = waiting, coherence
                if normal is not None and normal.frame is not None and current_grant():
                    # Reading the continuing ISS raster must not move the
                    # independent grant window anchored on our request.
                    grant_clock = replace(self.clock)
                    self._emit(normal, result)
                    self.clock = grant_clock

    @p4prepare.reader
    def read_window(self, audio, origin, *, within=None, answered=False, **kwargs):
        """`within` is the time in seconds to the answer decision this read
        precedes; `answered` says that decision is an answer already owed to a
        body whose repeat this slot holds."""
        self._read_by = None if within is None else monotonic()+within
        self._read_answered = answered
        try:
            return self._read_window(audio, origin, **kwargs)
        finally:
            self._read_by, self._read_answered = None, False

    def _read_window(self, audio, origin, *, carrier_end=None, whole=False, work=None,
                     long_fallback=False, reacquire=True, body_head=None, prepared=None):
        if work is not None:
            return self._read_hold_body(audio, origin, work=work) if whole else []
        self.consumed = None
        if not (self.admitted or self.expected):
            return []
        audio = np.asarray(audio)
        if self.scan == 'incremental':
            self._retain_scan(audio, origin, carrier_end)
        result = []
        hits = []
        if prepared is not None:
            if prepared == 'normal':
                self._normal_baseband = None
                packet, _ = self._normal_long(audio, origin, alias=True)
            elif prepared == 'sf16':
                packet, _ = self._long(audio, origin)
            else:
                packet = self._sf8_long(audio, origin)
            if packet is not None:
                self._emit(packet, result)
            return result
        if self.clock:
            if body_head is not None:
                obs = self._body_extent(audio, origin, body_head)
            else:
                obs = self._word(audio, origin, whole=whole)
            if obs:
                hits = [obs]
        if not hits and carrier_end is not None:
            cut = max(0, carrier_end - origin)
            hits = p4oracle.word_tail(audio[cut:], self.fs, origin=origin + cut)
        placed_packet = self.clock and self.clock.expects == Expect.PACKET
        packet = self._packet(audio, origin, long_fallback=long_fallback) if whole and not hits and placed_packet else None
        pending = self._classification(self.clock.next_due) if self.clock else None
        pending_packet = (pending is not None and self.clock.expects == Expect.PACKET
                          and (pending.kind == Kind.NORMAL or pending.kind in (Kind.LONG, Kind.CHIRP)
                               and origin+len(audio) < pending.stream_sample+round(3.35*self.fs)))
        if self.clock and (packet is not None or pending_packet):
            self.clock.misses = 0
        elif self.clock and not hits:
            horizon = (WORD_HORIZON_S if self.clock.expects == Expect.WORD else
                       3.355 if self.peer_watch is not None and self.clock.cycle_s == self.timing.period(Kind.LONG) else .85)
            if (whole or self.clock.expects == Expect.WORD) and origin+len(audio) >= self.clock.next_due+round(horizon*self.fs):
                if self._missed_due != self.clock.next_due:
                    self.clock.misses += 1
                    self._missed_due = self.clock.next_due
        if self.scan == 'incremental':
            # Provisional packet/energy evidence cannot suppress acquisition.
            if hits or packet is not None and not packet.provisional:
                self._scan_misses = 0
            elif (self.clock and whole and origin+len(audio) >= self.clock.next_due
                    + round(.85*self.fs) and self._scan_missed_due != self.clock.next_due):
                self._scan_misses += 1
                self._scan_missed_due = self.clock.next_due
        if (reacquire and self.scan == 'legacy' and not hits and packet is None and not pending_packet
                and (not self.clock or self.clock.misses >= 3)):
            end = carrier_end or origin
            if self.last_emission:
                end = max(
                    end,
                    self.last_emission.stream_sample
                    + round(self.last_emission.duration_s * self.fs),
                )
            cut = max(0, end - origin)
            hits = p4oracle.word_scan(
                audio[cut:], self.fs, self.cfo_hz, origin=origin + cut, whole=whole,
                gaps=self._gaps(audio[cut:], origin + cut)
            )
        for obs in hits:
            obs = self._ladder_word(obs, origin + len(audio))
            available = origin + len(audio) - obs.stream_sample
            if self.breakin and available < round(0.240 * self.fs):
                obs = replace(obs, provisional=True,
                              symbols_read=min(20, round(available * 112.5 / self.fs)))
            self._emit(obs, result, audio, origin, whole=whole)
        if not hits:
            self._grant_take(audio, origin, result)
            self._rung_slot_short(audio, origin, result)
        if whole and not hits and not placed_packet:
            packet = self._packet(audio, origin, long_fallback=long_fallback)
        if packet:
            self._emit(packet, result)
        if self.scan == 'incremental':
            # Successful placement resets clock misses in _emit. Re-evaluate
            # fallback eligibility afterwards; pending edges resolve separately.
            self._scan_eligible = (not self.clock or self.clock.misses >= 3
                                   or self._scan_misses >= 3)
        if whole:
            self._read_peer_normal(audio, origin, result)
        if whole:
            heads = list(self._body_heads.values()) if self.hold is not None else [self.pending_body]
            for head in heads:
                if head is None or head.provisional or head.stream_sample in self._body_attempted:
                    continue
                end = head.stream_sample + round(.805 * self.fs)
                if origin + len(audio) < end:
                    continue
                if self._read_answered:
                    # The repeat of a body already read and owed its answer:
                    # read after the key, it would be answered again (K4MSU
                    # 11-25 51.029).
                    self._body_attempted.add(head.stream_sample)
                    self.live_events.append(dict(event='body decode', stage='dropped',
                                                 at=head.stream_sample))
                    continue
                started = monotonic()
                corrected = (p4oracle.body_carrier(audio, self.fs, origin, head)
                             if self._body_carrier_check else head)
                self._body_attempted.add(head.stream_sample)
                if self.hold is not None:
                    self.hold.acked_counter = self.acked_counter
                if corrected is not head:
                    # Spend one trellis on the better training hypothesis,
                    # preserving the old carrier and sums unless its CRC passes.
                    frame = p4oracle.body_after(audio, self.fs, origin, corrected)
                    if frame is not None and (self.hold is None
                            or self.hold.status_ok(frame, combined=False)):
                        self.live_events.append(dict(event='body carrier alias', at=head.stream_sample,
                            previous_cfo_hz=head.cfo_hz-p4words.CARRIER_HZ['Y27'],
                            cfo_hz=corrected.cfo_hz-p4words.CARRIER_HZ['Y27']))
                        if self.hold is not None:
                            self.hold.reset('carrier alias')
                        self._emit(corrected, result)
                        self._body_heads.pop(head.stream_sample, None)
                        self._body_attempted.add(corrected.stream_sample)
                        head = corrected
                    else:
                        frame = None
                else:
                    frame = (self.hold.inline(audio, origin, head) if self.hold is not None and head.placed
                             else p4oracle.body_after(audio, self.fs, origin, head))
                    now, spent = monotonic(), monotonic() - started
                    commit = None if self.normal_deadline is None else self.normal_deadline(head.stream_sample)
                    answered = max((e for e in self.emissions if e.stream_sample < head.stream_sample),
                                   key=lambda e: e.stream_sample, default=None)
                    if (frame is None and self.hold is not None and head.placed and len(self.hold.members) == 1
                            and answered is not None and answered.offers_turn
                            and not (commit is not None and now < commit <= now + 2 * spent)):
                        # The peer's answer to our offer is a lone copy, gone once
                        # we key, so it gets its timing read now unless that would
                        # hold back the answer's key: K4MSU-80 12-12 88.458 decodes
                        # only 0.4-0.6 ms ahead of its Y27's onset.
                        shift = round(.0005 * self.fs)
                        frame = next(filter(None, (
                            p4oracle.body_after(audio, self.fs, origin,
                                                replace(head, stream_sample=head.stream_sample + d))
                            for d in (-shift, shift))), None)
                self._body_carrier_check = frame is None
                self.live_events.append(dict(event='body decode', stage='inline', at=head.stream_sample,
                    elapsed_ms=1000*(monotonic()-started), accepted=frame is not None,
                    extent_s=head.extent_s, available_s=(origin+len(audio)-head.stream_sample)/self.fs,
                    copies=len(self.hold.members) if self.hold is not None else 1))
                if frame:
                    self._body(head, frame, origin, result)
                self._body_heads.pop(head.stream_sample, None)
                if self.pending_body and self.pending_body.stream_sample == head.stream_sample:
                    self.pending_body = None
        for old in list(self.observations):
            if not old.provisional:
                continue
            if (old.kind == Kind.WORD and old.word not in (None, 'BREAKIN', 'Y27')
                    and self.peer_watch is not None
                    and self.peer_watch.passive
                    and self._watch_read_generation == self.peer_watch.generation):
                continue
            if (old.kind == Kind.CHIRP and old.stream_sample < origin
                    and self.clock is not None and self.clock.expects == Expect.PACKET
                    and abs(self.clock.next_due-old.stream_sample) <= round(.035*self.fs)
                    and self.has_chirp_header(old.stream_sample)):
                # Missing prefix bytes are not a failed CRC or cadence evidence.
                continue
            if old.kind == Kind.WORD:
                horizon = old.stream_sample + round(self._word_horizon(old) * self.fs)
            else:
                if not whole:
                    continue
                horizon = old.stream_sample + round(3.35 * self.fs)
                for start, duration in (() if old.kind in (Kind.LONG, Kind.CHIRP) else self._bursts(audio, origin)):
                    if (
                        abs(origin + round(start * self.fs) - old.stream_sample)
                        < self.fs // 10
                        and start + duration < len(audio) / self.fs - 0.005
                    ):
                        horizon = origin + round((start + duration + 0.005) * self.fs)
            if origin + len(audio) >= horizon:
                if old.kind == Kind.CHIRP:
                    self._reject_chirp_header(old.stream_sample)
                self.observations.remove(old)
                if (self.close_lease is not None
                        and old.stream_sample == self.close_lease.first_request):
                    self.close_lease.first_request = None
                self._body_heads.pop(old.stream_sample, None)
                result.append(
                    RegisteredObservation(
                        old,
                        Registered.EXPIRED,
                        old,
                        self._answered.get(old.stream_sample),
                        self._responds_to.get(old.stream_sample),
                    )
                )
                if self.hold is not None:
                    self._live(result[-1])
                if self.breakin:
                    self.registrations.append(result[-1])
                if self.pending_body == old:
                    self.pending_body = None
        return result

    def _read_hold_body(self, audio, origin, *, work):
        """Deferred P1 takeover bodies have no blind packet-search authority."""
        if not (self.admitted or self.expected) or not work.admits('window'):
            return []
        result = []
        heads = list(self._body_heads.values()) if self.hold else [self.pending_body]
        for head in heads:
            if head is None or head.stream_sample in self._body_attempted:
                continue
            end = head.stream_sample+round(.810*self.fs)
            if head.provisional or origin+len(audio) < end:
                continue
            if not work.admits('body'):
                break
            lo = max(0, head.stream_sample-origin-round(.035*self.fs))
            hi = min(len(audio), end-origin+round(.025*self.fs))
            if any(a < end and b > head.stream_sample+round(.240*self.fs)
                   for a, b in self.capture_gaps):
                continue
            deferred = len(work.deferred)
            frame = p4oracle.body_after(np.asarray(audio)[lo:hi], self.fs,
                                         origin+lo, head, work=work)
            if len(work.deferred) > deferred:
                break
            self._body_attempted.add(head.stream_sample)
            if frame is not None:
                self._body(head, frame, origin, result)
            self._body_heads.pop(head.stream_sample, None)
        return result

    @p4prepare.reader
    def read_long_answer(self, audio, origin):
        return self.read_window(audio, origin, whole=True)
