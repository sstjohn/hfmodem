// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! S1 boundary records and the device-facing traits (S1 design §2–§3).
//!
//! No trait method here takes a path, descriptor, socket or device name.

use arrayvec::ArrayVec;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundaryError {
    ZeroDenominator,
    InvertedRange,
    InvalidSlot,
    Capacity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArithmeticFault {
    Overflow,
    OutsideMap,
    FpEnvironment,
}

/// A repeated, skipped or decreasing sequence number stops the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SeqFault {
    pub expected: u64,
    pub got: u64,
}

/// One record stream's sequence: issued or checked from 0, one at a time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Sequence {
    next: u64,
}

impl Sequence {
    pub fn next(&self) -> u64 {
        self.next
    }

    pub fn issue(&mut self) -> Result<u64, ArithmeticFault> {
        let seq = self.next;
        self.next = seq.checked_add(1).ok_or(ArithmeticFault::Overflow)?;
        Ok(seq)
    }

    pub fn accept(&mut self, got: u64) -> Result<(), SeqFault> {
        if got != self.next {
            return Err(SeqFault {
                expected: self.next,
                got,
            });
        }
        self.next = got.checked_add(1).ok_or(SeqFault {
            expected: u64::MAX,
            got,
        })?;
        Ok(())
    }
}

/// Reduced, `den > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rational {
    num: i64,
    den: u32,
}

impl Rational {
    pub fn new(num: i64, den: u32) -> Result<Self, BoundaryError> {
        if den == 0 {
            return Err(BoundaryError::ZeroDenominator);
        }
        let g = gcd(num.unsigned_abs(), u64::from(den));
        Ok(Self {
            num: num / g as i64,
            den: den / g as u32,
        })
    }

    pub const fn integer(n: i64) -> Self {
        Self { num: n, den: 1 }
    }

    pub fn num(&self) -> i64 {
        self.num
    }

    pub fn den(&self) -> u32 {
        self.den
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

/// Half-open sample interval, `begin <= end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SampleRange {
    begin: i64,
    end: i64,
}

impl SampleRange {
    pub fn new(begin: i64, end: i64) -> Result<Self, BoundaryError> {
        if begin > end {
            return Err(BoundaryError::InvertedRange);
        }
        Ok(Self { begin, end })
    }

    pub fn begin(&self) -> i64 {
        self.begin
    }

    pub fn end(&self) -> i64 {
        self.end
    }

    pub fn len(&self) -> u64 {
        self.end.abs_diff(self.begin)
    }

    pub fn is_empty(&self) -> bool {
        self.begin == self.end
    }

    pub fn contains(&self, s: i64) -> bool {
        self.begin <= s && s < self.end
    }

    pub fn intersects(&self, other: &SampleRange) -> bool {
        self.begin < other.end && other.begin < self.end
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClockId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonoNs(pub i64);

/// SHA-256.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest(pub [u8; 32]);

/// Orders by connect, then reference issue order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId {
    connect_gen: u32,
    ordinal: u32,
}

impl RequestId {
    pub fn new(connect_gen: u32, ordinal: u32) -> Self {
        Self {
            connect_gen,
            ordinal,
        }
    }

    pub fn connect_gen(&self) -> u32 {
        self.connect_gen
    }

    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Epochs {
    pub loss: u32,
    pub mapping: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gap {
    None,
    Known(u64),
    Unknown { uncertainty_samples: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StampQuality {
    Qualified,
    Degraded,
    Unknown,
}

/// S0 §7's opportunity key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpportunityId {
    pub session_id: u128,
    pub grid_epoch: u32,
    pub raster_index: i64,
    pub subslot: u8,
    pub direction: u8,
}

/// Digest of mono little-endian f32 PCM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WaveformId(pub Digest);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EmissionId {
    pub opportunity_id: OpportunityId,
    pub attempt: u16,
}

// §3.1

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SampleMap {
    pub clock: ClockId,
    pub epochs: Epochs,
    pub origin_sample: i64,
    pub origin_ns: MonoNs,
    /// Samples per second.
    pub rate: Rational,
    pub rate_interval: SampleRange,
    pub uncertainty_ns: u32,
    pub quality: StampQuality,
    pub valid: SampleRange,
    pub calibration_id: u32,
}

impl SampleMap {
    pub fn to_ns(&self, s: i64) -> Result<MonoNs, ArithmeticFault> {
        if !self.valid.contains(s) {
            return Err(ArithmeticFault::OutsideMap);
        }
        self.at(s)
    }

    /// The instant of a boundary between samples, so a block's exclusive end
    /// maps too: edges `valid.begin..=valid.end`.
    pub fn edge_to_ns(&self, edge: i64) -> Result<MonoNs, ArithmeticFault> {
        if edge < self.valid.begin || edge > self.valid.end {
            return Err(ArithmeticFault::OutsideMap);
        }
        self.at(edge)
    }

    fn at(&self, s: i64) -> Result<MonoNs, ArithmeticFault> {
        if self.rate.num <= 0 {
            return Err(ArithmeticFault::OutsideMap);
        }
        let scaled = (i128::from(s) - i128::from(self.origin_sample))
            * 1_000_000_000
            * i128::from(self.rate.den);
        let ns = i128::from(self.origin_ns.0) + scaled.div_euclid(i128::from(self.rate.num));
        i64::try_from(ns)
            .map(MonoNs)
            .map_err(|_| ArithmeticFault::Overflow)
    }
}

pub trait SampleClock {
    fn map(&self) -> &SampleMap;
}

pub trait HostClock {
    fn clock(&self) -> ClockId;
    fn now(&mut self) -> MonoNs;
}

// §3.2

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleFormat {
    I16,
    F32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CaptureBlock {
    pub block_seq: u64,
    pub stream: StreamId,
    pub sample_begin: i64,
    pub frame_count: u32,
    pub source_channels: u8,
    pub channel: u8,
    pub format: SampleFormat,
    pub adc_begin_ns: Option<MonoNs>,
    pub adc_end_ns: Option<MonoNs>,
    pub capture_uncertainty_ns: Option<u32>,
    pub stamp_quality: StampQuality,
    pub callback_entry_ns: MonoNs,
    pub delivery_publish_ns: MonoNs,
    pub epochs: Epochs,
    pub gap_before: Gap,
    pub status: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CaptureFault {
    BlockExceedsBuffer,
    TapeMismatch,
    EmptyBlock,
    Arithmetic(ArithmeticFault),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CapturePoll {
    Block(CaptureBlock),
    Pending { next: MonoNs },
    Eof { final_sample: i64 },
    Refused(CaptureFault),
}

pub trait CaptureSource {
    fn poll(&mut self, now: MonoNs, out: &mut [f32]) -> CapturePoll;
}

// §3.3, request side: what a script line carries into `PreparedRx::submit`.

/// The descriptor N4026's `LiveReads` passed. Seconds stay f64 and no decoded
/// state rides along, so S1b cannot bypass acquisition.
#[derive(Clone, Debug, PartialEq)]
pub enum RxParams {
    Rolling {
        acquiring: bool,
        linked: bool,
        mycall: ArrayVec<u8, 16>,
        strict: bool,
        cs_max_errors: u32,
    },
    Packet,
    Profile,
    Control {
        at_s: f64,
    },
    Timing {
        at_s: f64,
    },
    Grid {
        since_tx: i64,
        positions_s: ArrayVec<f64, 64>,
        threshold: f64,
    },
    Acquire {
        at_s: f64,
        duration_s: f64,
        span_s: f64,
    },
}

/// The variant of a request's `RxParams`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RxKind {
    Rolling,
    Packet,
    Profile,
    Control,
    Timing,
    Grid,
    Acquire,
}

impl RxKind {
    pub const ALL: [Self; 7] = [
        Self::Rolling,
        Self::Packet,
        Self::Profile,
        Self::Control,
        Self::Timing,
        Self::Grid,
        Self::Acquire,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Rolling => "rolling",
            Self::Packet => "packet",
            Self::Profile => "profile",
            Self::Control => "control",
            Self::Timing => "timing",
            Self::Grid => "grid",
            Self::Acquire => "acquire",
        }
    }
}

impl RxParams {
    pub fn kind(&self) -> RxKind {
        match self {
            Self::Rolling { .. } => RxKind::Rolling,
            Self::Packet => RxKind::Packet,
            Self::Profile => RxKind::Profile,
            Self::Control { .. } => RxKind::Control,
            Self::Timing { .. } => RxKind::Timing,
            Self::Grid { .. } => RxKind::Grid,
            Self::Acquire { .. } => RxKind::Acquire,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Common {
    pub duration_s: f64,
    pub acquire_hop_s: f64,
    pub acquire_span_s: f64,
    pub frequencies: [Rational; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct RxRequest {
    pub id: RequestId,
    pub support: SampleRange,
    /// Samples of `support` outside `valid` read as zero (padding).
    pub valid: SampleRange,
    pub release_sample: i64,
    pub cutoff_sample: i64,
    pub common: Common,
    pub params: RxParams,
}

// §3.3, response side: what `PreparedRx` returns and holds.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RxStatus {
    Complete,
    Incomplete {
        missing: SampleRange,
    },
    /// The support's epochs changed before the request completed.
    Stale,
    Cancelled,
}

/// A slot in the engine's output arena; its generation advances on release.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OutputsRef {
    pub slot: u32,
    pub generation: u32,
}

/// Names a packet candidate natively (design §4.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CandidateKey {
    pub pass: u8,
    pub baud: u16,
    pub onset: u32,
    /// 0 normal, 1 inverted.
    pub polarity: u8,
    /// Request-relative.
    pub start: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrialSelection {
    Selected,
    /// Accepted, but an earlier candidate was the one delivered.
    DiscardedAfterFirst,
    Rejected,
}

/// One packet candidate's outcome (design §4.2): `reasons` holds the
/// `TRIAL_*` bits of every gate it failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TrialRow {
    pub key: CandidateKey,
    pub reasons: u8,
    pub selection: TrialSelection,
}

pub const TRIAL_CRC: u8 = 1;
pub const TRIAL_EYE: u8 = 1 << 1;
pub const TRIAL_PREFIX: u8 = 1 << 2;
/// The pass was prepared and never enumerated.
pub const TRIAL_UNCONSUMED: u8 = 1 << 3;
pub const TRIAL_DEDUP: u8 = 1 << 4;
/// Trial rows one request may record: both bauds, passes and polarities of
/// the 16,384 starts a prepared read admits, and room for a rolling read's
/// several packet scans. The generated fixtures' busiest request records
/// 52,976 (`perf/s1_fixtures.py` reports it); their test holds a fourfold
/// margin.
pub const TRIAL_ROWS_MAX: usize = 1 << 18;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TrialSummary {
    pub count: u32,
    pub digest: Digest,
}

/// Work charged to one operation, or summed over a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WorkCounters {
    pub samples_ingested: u64,
    pub samples_reread: u64,
    pub tone_blocks_built: u64,
    pub hann_blocks_computed: u64,
    pub hann_blocks_shared: u64,
    pub hann_blocks_rebuilt: u64,
    pub cache_evictions: u64,
    pub copies: u64,
    pub copy_bytes: u64,
    pub allocations: u64,
    pub allocation_bytes: u64,
    pub units: u64,
    /// Driver polls a read's steps made: its units, and the polls that end
    /// inside one, at a checkpoint S1a did not count as a unit's end. A
    /// step's `units_per_step` bounds these.
    pub polls: u64,
    /// Threshold-triggered or precision-rescue recomputation; S1 has no path.
    pub precision_recomputes: u64,
    pub history_high_water_samples: u64,
}

impl WorkCounters {
    /// Adds every count; the high water takes the larger.
    pub fn absorb(&mut self, other: &Self) {
        let WorkCounters {
            samples_ingested,
            samples_reread,
            tone_blocks_built,
            hann_blocks_computed,
            hann_blocks_shared,
            hann_blocks_rebuilt,
            cache_evictions,
            copies,
            copy_bytes,
            allocations,
            allocation_bytes,
            units,
            polls,
            precision_recomputes,
            history_high_water_samples,
        } = *other;
        self.samples_ingested += samples_ingested;
        self.samples_reread += samples_reread;
        self.tone_blocks_built += tone_blocks_built;
        self.hann_blocks_computed += hann_blocks_computed;
        self.hann_blocks_shared += hann_blocks_shared;
        self.hann_blocks_rebuilt += hann_blocks_rebuilt;
        self.cache_evictions += cache_evictions;
        self.copies += copies;
        self.copy_bytes += copy_bytes;
        self.allocations += allocations;
        self.allocation_bytes += allocation_bytes;
        self.units += units;
        self.polls += polls;
        self.precision_recomputes += precision_recomputes;
        self.history_high_water_samples = self
            .history_high_water_samples
            .max(history_high_water_samples);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RxVerdict {
    pub seq: u64,
    pub id: RequestId,
    pub status: RxStatus,
    pub support: SampleRange,
    pub support_epochs: Epochs,
    pub selected: ArrayVec<CandidateKey, 128>,
    pub trials: TrialSummary,
    pub outputs: OutputsRef,
    pub decision_digest: Digest,
    pub bits_digest: Digest,
    pub counters: WorkCounters,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DispositionKind {
    Committed,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Disposition {
    pub seq: u64,
    pub id: RequestId,
    pub kind: DispositionKind,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum StepOutcome {
    Verdict(RxVerdict),
    Yielded,
    WaitingForSupport { until: i64 },
    Idle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IngestReceipt {
    pub block_seq: u64,
    pub accepted: SampleRange,
    pub retired_floor: i64,
    pub history_samples: u32,
    pub epochs: Epochs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RxFault {
    SeqFault(SeqFault),
    Stale,
    Capacity,
    CoverageLost {
        id: RequestId,
        range: SampleRange,
    },
    NotDisposable {
        id: RequestId,
    },
    Arithmetic(ArithmeticFault),
    /// A block whose `sample_begin` disagrees with the previous end and its gap.
    Discontinuous {
        expected: i64,
        got: i64,
    },
    /// A kernel refused its input.
    Kernel(&'static str),
}

impl From<SeqFault> for RxFault {
    fn from(fault: SeqFault) -> Self {
        Self::SeqFault(fault)
    }
}

impl From<ArithmeticFault> for RxFault {
    fn from(fault: ArithmeticFault) -> Self {
        Self::Arithmetic(fault)
    }
}

// §4.2: the outputs a verdict publishes, schema version 1.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Control {
    pub index: u8,
    pub errors: u8,
    pub sense: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ControlSource {
    Anchor,
    Head,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Packet {
    pub payload: ArrayVec<u8, 64>,
    pub status: u8,
    pub header: u8,
    pub baud: u16,
    pub inverted: bool,
    pub breakin: bool,
    /// Request-relative sample of the first bit; `None` for a combined packet.
    pub start: Option<i64>,
    /// Bit offset, 0..=16, into the accumulator aligned to its first copy.
    pub combine_origin_bits: Option<u8>,
}

/// In proposal order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryOp {
    Append { baud: u16, copy_id: u64 },
    Eviction { baud: u16, copy_id: u64 },
    Clear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObservationKind {
    Cs,
    Unassigned,
    Search,
    Connect,
    CallB,
    Packet,
    Fsk,
    P1Reply,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Connect {
    pub variant: ArrayVec<u8, 24>,
    pub callsign: ArrayVec<u8, 16>,
    pub inverted: bool,
    pub offset_hz: f64,
    pub errors: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reply {
    pub ms: f64,
    pub concurrency: f64,
    pub weaker_db: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub t_s: f64,
    pub kind: ObservationKind,
    pub control: Option<Control>,
    pub acquired: bool,
    pub connect: Option<Connect>,
    pub packet: Option<Packet>,
    pub reply: Option<Reply>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Acquired {
    pub control: u32,
    pub offset_s: f64,
    pub sense: u8,
}

pub const PROFILE_FRAMES_MAX: usize = 27_300;
pub const OBSERVATIONS_MAX: usize = 1024;

/// The large lists are heap vectors held to their schema caps
/// ([`PROFILE_FRAMES_MAX`], [`OBSERVATIONS_MAX`]); a longer one is refused.
#[derive(Clone, Debug, PartialEq)]
pub enum RxOutputs {
    Profile {
        p1: Vec<f64>,
        wide: Vec<f64>,
        centres: Vec<f64>,
    },
    Packet {
        packet: Option<Packet>,
        ops: ArrayVec<MemoryOp, 64>,
        memory_version: u64,
    },
    Control {
        control: Option<Control>,
        source: Option<ControlSource>,
    },
    Grid {
        selected: Option<(Control, f64, f64)>,
        trials: u32,
    },
    Acquire {
        acquired: Option<Acquired>,
        trials: u32,
    },
    Timing(Option<f64>),
    Rolling(Vec<Observation>),
}

// §3.3, semantic state: what a commit changes and a snapshot restores.

/// Packet memory (`H/shrike/p1rx.py:2333`): lanes for 100 and 200 baud.
pub use crate::receive::p1_memory::{Copy as MemoryCopy, Lane, Memory as PacketMemory};

/// The receiver's semantic state, apart from every derived cache. N4026's
/// rolling read starts each read afresh, so no rolling state crosses reads.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct P1State {
    pub memory: PacketMemory,
    pub memory_version: u64,
}

pub trait PreparedRx {
    fn ingest(&mut self, block: &CaptureBlock, pcm: &[f32]) -> Result<IngestReceipt, RxFault>;
    fn submit(&mut self, req: &RxRequest) -> Result<(), RxFault>;
    /// Runs the head request to its next checkpoint.
    fn step(&mut self) -> Result<StepOutcome, RxFault>;
    fn commit(&mut self, id: RequestId) -> Result<Disposition, RxFault>;
    fn cancel(&mut self, id: RequestId) -> Result<Disposition, RxFault>;
    fn clear_memory(&mut self) -> Result<(), RxFault>;
    fn reset(&mut self, connect_gen: u32, start: i64) -> Result<(), RxFault>;
    fn finish(&mut self, final_sample: i64) -> Result<(), RxFault>;
    /// `reset`'s cancellations, in order; those beyond `out` stay queued.
    fn drain_dispositions(&mut self, out: &mut [Disposition]) -> usize;
    /// `None` once released.
    fn outputs(&self, r: OutputsRef) -> Option<&RxOutputs>;
    fn release(&mut self, r: OutputsRef);
}

/// Harness only, outside timed intervals.
pub trait Snapshot {
    fn state(&self) -> &P1State;
    fn restore(&mut self, s: P1State);
}

// §3.4

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PlanRow {
    pub plan_id: u64,
    pub opportunity_id: OpportunityId,
    pub path_id: u32,
    pub predicate: u32,
    pub required_request: RequestId,
    pub required_decision: Digest,
    pub waveform: WaveformId,
    pub frames: u32,
    pub transition_id: u32,
    pub credit_delta: i32,
    pub next_default: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Capsule {
    pub capsule_id: u64,
    pub waveform: WaveformId,
    pub frames: u32,
    pub max_key_samples: u32,
}

pub const PLAN_ROWS_MAX: usize = 32;

pub trait FixturePlans {
    /// Reference order, at most [`PLAN_ROWS_MAX`].
    fn rows(&self, opp: &OpportunityId, path_id: u32) -> &[PlanRow];
    fn default_capsule(&self, opp: &OpportunityId, path_id: u32) -> Option<&Capsule>;
    fn pcm(&self, w: &WaveformId) -> Option<&[f32]>;
}

// §3.5

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DacFlags(u8);

impl DacFlags {
    pub const UNDERRUN: Self = Self(1);
    pub const SHORT_WRITE: Self = Self(1 << 1);
    pub const MAPPING_LOST: Self = Self(1 << 2);
    pub const ENDPOINT_DEAD: Self = Self(1 << 3);
    pub const TERMINAL: Self = Self(1 << 4);

    pub fn empty() -> Self {
        Self(0)
    }

    pub fn bits(&self) -> u8 {
        self.0
    }

    pub fn contains(&self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for DacFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for DacFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Emission<'a> {
    pub emission_id: EmissionId,
    pub waveform: WaveformId,
    pub pcm: &'a [f32],
    pub sample_start: i64,
    pub clock: ClockId,
    pub epochs: Epochs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DacStatus {
    pub seq: u64,
    pub emission_id: EmissionId,
    pub clock: ClockId,
    pub epochs: Epochs,
    pub reached_sample: i64,
    pub dac_ns: Option<MonoNs>,
    pub uncertainty_ns: Option<u32>,
    pub flags: DacFlags,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OutputFault {
    WaveformMismatch,
    Stale,
    EndpointDead,
    Arithmetic(ArithmeticFault),
}

pub trait OutputSink {
    fn submit(&mut self, e: &Emission<'_>) -> Result<(), OutputFault>;
    fn poll(&mut self, now: MonoNs) -> Option<DacStatus>;
}

// §3.6

/// One of the four plan slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Slot(u8);

impl Slot {
    pub const COUNT: usize = 4;

    pub fn new(index: u8) -> Result<Self, BoundaryError> {
        if usize::from(index) >= Self::COUNT {
            return Err(BoundaryError::InvalidSlot);
        }
        Ok(Self(index))
    }

    pub fn index(&self) -> usize {
        usize::from(self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KeyPlan {
    pub authority_gen: u64,
    pub config_gen: u64,
    pub slot: Slot,
    pub plan_seq: u64,
    pub clock: ClockId,
    pub epochs: Epochs,
    pub samples: SampleRange,
    pub k_ns: MonoNs,
    pub u_ns: MonoNs,
    pub c_ns: MonoNs,
    pub uncertainty_ns: u32,
    pub waveform: WaveformId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefuseReason {
    OutOfOrder,
    Unacknowledged,
    /// `u_ns > c_ns`.
    Window,
    /// `k_ns − now` below the lead.
    Late,
    Stale,
    Stopped,
    /// A scripted refusal.
    Refused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyRecordKind {
    Accepted,
    Refused(RefuseReason),
    Pending,
    Logged { k: MonoNs, u: MonoNs, c: MonoNs },
    Stopped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KeyRecord {
    pub seq: u64,
    pub plan_seq: u64,
    pub at: MonoNs,
    pub kind: KeyRecordKind,
}

pub trait KeySink {
    fn publish(&mut self, now: MonoNs, plan: &KeyPlan);
    fn advance(&mut self, now: MonoNs);
    fn ack(&mut self, slot: Slot, plan_seq: u64) -> Result<(), RefuseReason>;
    fn stop(&mut self, now: MonoNs);
    /// Records beyond `out` stay queued.
    fn drain(&mut self, out: &mut [KeyRecord]) -> usize;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(rate: Rational) -> SampleMap {
        SampleMap {
            clock: ClockId(1),
            epochs: Epochs::default(),
            origin_sample: 1000,
            origin_ns: MonoNs(5_000_000_000),
            rate,
            rate_interval: SampleRange::new(0, i64::MAX).unwrap(),
            uncertainty_ns: 0,
            quality: StampQuality::Qualified,
            valid: SampleRange::new(0, 1 << 40).unwrap(),
            calibration_id: 0,
        }
    }

    #[test]
    fn rationals_reduce_and_refuse_zero_denominators() {
        let r = Rational::new(-96000, 2).unwrap();
        assert_eq!((r.num(), r.den()), (-48000, 1));
        assert_eq!(Rational::new(0, 7).unwrap(), Rational::new(0, 1).unwrap());
        assert_eq!(Rational::new(1, 0), Err(BoundaryError::ZeroDenominator));
    }

    #[test]
    fn ranges_are_half_open_and_ordered() {
        assert_eq!(SampleRange::new(5, 4), Err(BoundaryError::InvertedRange));
        let r = SampleRange::new(4, 8).unwrap();
        assert!(r.contains(4) && !r.contains(8));
        assert!(!r.intersects(&SampleRange::new(8, 9).unwrap()));
        assert!(r.intersects(&SampleRange::new(7, 9).unwrap()));
        assert_eq!(r.len(), 4);
    }

    #[test]
    fn sample_map_floors_in_i128_and_refuses_outside_valid() {
        let m = map(Rational::integer(48000));
        assert_eq!(m.to_ns(1000), Ok(MonoNs(5_000_000_000)));
        assert_eq!(m.to_ns(1001), Ok(MonoNs(5_000_020_833)));
        assert_eq!(m.to_ns(999), Ok(MonoNs(4_999_979_166)));
        assert_eq!(m.to_ns(49000), Ok(MonoNs(6_000_000_000)));
        assert_eq!(m.to_ns(-1), Err(ArithmeticFault::OutsideMap));
        assert_eq!(m.to_ns(1 << 40), Err(ArithmeticFault::OutsideMap));
        let drifted = map(Rational::new(48000 * 1_000_001, 1_000_000).unwrap());
        assert_eq!(drifted.to_ns(49000), Ok(MonoNs(5_999_999_000)));
    }

    #[test]
    fn edges_map_through_the_exclusive_end() {
        let mut m = map(Rational::integer(48000));
        m.valid = SampleRange::new(0, 49000).unwrap();
        assert_eq!(m.to_ns(49000), Err(ArithmeticFault::OutsideMap));
        assert_eq!(m.edge_to_ns(49000), Ok(MonoNs(6_000_000_000)));
        assert_eq!(m.edge_to_ns(49001), Err(ArithmeticFault::OutsideMap));
        assert_eq!(m.edge_to_ns(-1), Err(ArithmeticFault::OutsideMap));
        assert_eq!(m.edge_to_ns(1001), m.to_ns(1001));
    }

    #[test]
    fn sample_map_refuses_i64_overflow() {
        let mut m = map(Rational::integer(1));
        m.valid = SampleRange::new(i64::MIN, i64::MAX).unwrap();
        assert_eq!(m.to_ns(i64::MAX - 1), Err(ArithmeticFault::Overflow));
    }

    #[test]
    fn sequences_refuse_repeat_skip_and_decrease() {
        let mut s = Sequence::default();
        s.accept(0).unwrap();
        s.accept(1).unwrap();
        assert_eq!(
            s.accept(1),
            Err(SeqFault {
                expected: 2,
                got: 1
            })
        );
        assert_eq!(
            s.accept(3),
            Err(SeqFault {
                expected: 2,
                got: 3
            })
        );
        assert_eq!(
            s.accept(0),
            Err(SeqFault {
                expected: 2,
                got: 0
            })
        );
        assert_eq!(s.issue(), Ok(2));
    }

    #[test]
    fn request_ids_order_by_connect_then_ordinal() {
        assert!(RequestId::new(0, 9) < RequestId::new(1, 0));
        assert!(RequestId::new(1, 0) < RequestId::new(1, 1));
    }

    #[test]
    fn slots_are_four() {
        assert!(Slot::new(3).is_ok());
        assert_eq!(Slot::new(4), Err(BoundaryError::InvalidSlot));
    }
}
