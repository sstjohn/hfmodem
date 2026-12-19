// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The S1a harness (S1 design §5): a fixture's script through `PreparedRx` on
//! this thread, every engine call metered whole, then the CPU2 model, the
//! periods and the comparison.

use std::{
    cell::Cell,
    collections::{BTreeMap, VecDeque},
    fs,
    path::{Path, PathBuf},
};

use hfmodem_engine::{
    boundary::*,
    p1::{Arithmetic, Config, P1Rx, Tones, UnitPolicy},
    receive::work,
};
use serde_json::{Value, json};

use crate::{
    compare,
    digest::{sha256, to_hex},
    fake::{capture::TapeCapture, clock::FakeClocks},
    fixture::{self, DataEntry, Fixture, Kind, Op},
    meter::{self, Allocations},
    model::{self, Job, JobKind, Release, Schedule, TieBreak},
    outputs::{self, Bounded, Digester},
    units::{Step, Units},
};

type Result<T> = std::result::Result<T, String>;

pub const CAPS: [&str; 6] = [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
];
pub const PERIOD: i64 = 60_000;
/// Past EOF the final block and `finish` are due this many samples later.
pub const KEEP_UP: i64 = 60_000;
pub const SEGMENT_CAPACITY: usize = 1 << 22;
pub const DISPATCH_SAMPLES: usize = 10_000;
const SLOTS: u32 = 64;
const BLOCK: i64 = 128;
/// A warm isolated read moves by a multiple of the 4096 segment, the 48
/// sample Hann residue and both oscillator periods (240, 30), so it reads
/// the same identity at new coordinates.
const SHIFT: i64 = 61_440;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Shared,
    Rebuilt,
    Isolated,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Rebuilt => "rebuilt",
            Self::Isolated => "isolated",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub fixture: PathBuf,
    pub data: PathBuf,
    pub mode: Mode,
    pub spans: bool,
    pub segment_capacity: usize,
    /// `None` runs each read to its verdict in one step.
    pub policy: Option<UnitPolicy>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Call {
    Ingest,
    Submit,
    Step,
    Release,
    Commit,
    Cancel,
    ClearMemory,
    Reset,
    Drain,
    Finish,
    Construct,
    Empty,
}

impl Call {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ingest => "ingest",
            Self::Submit => "submit",
            Self::Step => "step",
            Self::Release => "release",
            Self::Commit => "commit",
            Self::Cancel => "cancel",
            Self::ClearMemory => "clear_memory",
            Self::Reset => "reset",
            Self::Drain => "drain_dispositions",
            Self::Finish => "finish",
            Self::Construct => "construct",
            Self::Empty => "empty",
        }
    }
}

const STAGES: usize = work::STAGES.len();

#[derive(Clone, Copy, Debug)]
pub struct Record {
    pub call: Call,
    pub job: u32,
    pub cpu_ns: u32,
    pub allocations: u32,
    pub allocated_bytes: u64,
    /// The period the capture frontier was in when the call was made.
    pub frontier_period: u32,
}

thread_local! {
    static SPAN: Cell<(u64, usize)> = const { Cell::new((0, 0)) };
    static STAGE_NS: Cell<[u64; STAGES]> = const { Cell::new([0; STAGES]) };
}

fn charge(until: u64) {
    let (last, stage) = SPAN.get();
    let mut ns = STAGE_NS.get();
    ns[stage] += until - last;
    STAGE_NS.set(ns);
}

/// Each unit's CPU goes to the stage current when it began.
fn observe(stage: usize) {
    let now = meter::thread_cpu_ns();
    charge(now);
    SPAN.set((now, stage));
}

/// The segment arena: one record per metered engine call, outside engine pools.
struct Meter {
    records: Vec<Record>,
    stages: Option<Vec<[u64; STAGES]>>,
    capacity: usize,
}

impl Meter {
    fn new(capacity: usize, spans: bool) -> Self {
        Self {
            records: Vec::with_capacity(capacity),
            stages: spans.then(|| Vec::with_capacity(capacity)),
            capacity,
        }
    }

    fn call<T>(
        &mut self,
        call: Call,
        job: usize,
        period: usize,
        f: impl FnOnce() -> T,
    ) -> Result<T> {
        if self.records.len() == self.capacity {
            return Err(format!("segment arena full at {} records", self.capacity));
        }
        let spanned = self.stages.is_some();
        let labelled = meter::label((call.name(), job as u32));
        let a0 = meter::thread_allocations();
        let c0 = meter::thread_cpu_ns();
        if spanned {
            work::set_stage(STAGES - 1);
            STAGE_NS.set([0; STAGES]);
            SPAN.set((c0, STAGES - 1));
        }
        let value = f();
        let c1 = meter::thread_cpu_ns();
        let a = meter::thread_allocations().since(a0);
        drop(labelled);
        if let Some(stages) = &mut self.stages {
            charge(c1);
            stages.push(STAGE_NS.get());
        }
        let cpu_ns = u32::try_from(c1 - c0)
            .map_err(|_| format!("{} call of 2^32 ns or more", call.name()))?;
        self.records.push(Record {
            call,
            job: job as u32,
            cpu_ns,
            allocations: a.count.min(u64::from(u32::MAX)) as u32,
            allocated_bytes: a.bytes,
            frontier_period: period as u32,
        });
        Ok(value)
    }
}

fn fault(at: &str, f: RxFault) -> String {
    format!("{at}: engine refused: {f:?}")
}

/// The engine as the harness drives it, counting every call it receives, so
/// a call the meter did not record fails the run. `outputs` is the read the
/// harness's output copy makes, harness work outside the model, and is not
/// counted.
pub struct Counted<R> {
    pub inner: R,
    pub calls: [u64; ENGINE_CALLS],
}

/// The `Call`s that are `PreparedRx` methods, `Ingest` through `Finish`.
pub const ENGINE_CALLS: usize = Call::Finish as usize + 1;

impl<R> Counted<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            calls: [0; ENGINE_CALLS],
        }
    }

    fn count(&mut self, call: Call) -> &mut R {
        self.calls[call as usize] += 1;
        &mut self.inner
    }
}

impl<R: PreparedRx> PreparedRx for Counted<R> {
    fn ingest(
        &mut self,
        block: &CaptureBlock,
        pcm: &[f32],
    ) -> std::result::Result<IngestReceipt, RxFault> {
        self.count(Call::Ingest).ingest(block, pcm)
    }
    fn submit(&mut self, req: &RxRequest) -> std::result::Result<(), RxFault> {
        self.count(Call::Submit).submit(req)
    }
    fn step(&mut self) -> std::result::Result<StepOutcome, RxFault> {
        self.count(Call::Step).step()
    }
    fn commit(&mut self, id: RequestId) -> std::result::Result<Disposition, RxFault> {
        self.count(Call::Commit).commit(id)
    }
    fn cancel(&mut self, id: RequestId) -> std::result::Result<Disposition, RxFault> {
        self.count(Call::Cancel).cancel(id)
    }
    fn clear_memory(&mut self) -> std::result::Result<(), RxFault> {
        self.count(Call::ClearMemory).clear_memory()
    }
    fn reset(&mut self, connect_gen: u32, start: i64) -> std::result::Result<(), RxFault> {
        self.count(Call::Reset).reset(connect_gen, start)
    }
    fn finish(&mut self, final_sample: i64) -> std::result::Result<(), RxFault> {
        self.count(Call::Finish).finish(final_sample)
    }
    fn drain_dispositions(&mut self, out: &mut [Disposition]) -> usize {
        self.count(Call::Drain).drain_dispositions(out)
    }
    fn outputs(&self, r: OutputsRef) -> Option<&RxOutputs> {
        self.inner.outputs(r)
    }
    fn release(&mut self, r: OutputsRef) {
        self.count(Call::Release).release(r)
    }
}

impl<R: Snapshot> Snapshot for Counted<R> {
    fn state(&self) -> &P1State {
        self.inner.state()
    }
    fn restore(&mut self, s: P1State) {
        self.inner.restore(s)
    }
}

/// Every engine call made is a recorded segment of its category.
pub fn check_metered(records: &[Record], calls: &[u64; ENGINE_CALLS]) -> Result<()> {
    let mut metered = [0u64; ENGINE_CALLS];
    for r in records {
        if let Some(n) = metered.get_mut(r.call as usize) {
            *n += 1;
        }
    }
    for (i, (&made, &recorded)) in calls.iter().zip(&metered).enumerate() {
        if made != recorded {
            return Err(format!(
                "{} engine {} calls made, {recorded} metered",
                made,
                ENGINE[i].name()
            ));
        }
    }
    Ok(())
}

const ENGINE: [Call; ENGINE_CALLS] = [
    Call::Ingest,
    Call::Submit,
    Call::Step,
    Call::Release,
    Call::Commit,
    Call::Cancel,
    Call::ClearMemory,
    Call::Reset,
    Call::Drain,
    Call::Finish,
];

pub fn calls_json(calls: &[u64; ENGINE_CALLS]) -> Value {
    ENGINE
        .iter()
        .zip(calls)
        .map(|(k, v)| (k.name().to_string(), json!(v)))
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// The dispatch charge (§5.2): this loop's own cost around an empty call,
/// with span bookkeeping when the run is spanned.
pub fn dispatch_charge(spans: bool) -> Result<(u64, u64)> {
    let mut m = Meter::new(DISPATCH_SAMPLES, spans);
    let mut samples = Vec::with_capacity(DISPATCH_SAMPLES);
    for _ in 0..DISPATCH_SAMPLES {
        let t0 = meter::thread_cpu_ns();
        let outcome = m.call(Call::Empty, 0, 0, || Ok::<(), RxFault>(()))?;
        outcome.map_err(|f| fault("dispatch", f))?;
        samples.push(meter::thread_cpu_ns() - t0);
    }
    samples.sort_unstable();
    let p999 = samples[(samples.len() * 999).div_ceil(1000) - 1];
    Ok((p999, *samples.last().unwrap()))
}

/// The fixture opened and every operand read before any timed work.
pub struct Loaded {
    pub dir: PathBuf,
    pub fixture: Fixture,
    pub registry: Value,
    /// The registry file's SHA-256: it decides which output paths the
    /// digest encodes, so what a read's last polls cost.
    pub registry_digest: Digest,
    pub bounded: Bounded,
    pub witnesses: Vec<Value>,
    pub expected: Vec<Value>,
    pub capture: DataEntry,
    pub capture_bytes: Vec<u8>,
    pub eof: i64,
}

pub fn load(dir: &Path, data: &Path) -> Result<Loaded> {
    let l = load_script(dir, data)?;
    if l.fixture.manifest.kind != Kind::S1a {
        return Err(format!(
            "{:?} fixture: the S1a harness runs s1a fixtures",
            l.fixture.manifest.kind
        ));
    }
    Ok(l)
}

/// Any fixture whose script this harness can step, an S1b episode's
/// included, for a bootstrap of that episode's own reads (S1b design §3.2).
pub fn load_script(dir: &Path, data: &Path) -> Result<Loaded> {
    let fixture = fixture::open(dir, data).map_err(|e| format!("{}: {e:?}", dir.display()))?;
    if fixture.manifest.kind == Kind::Negative {
        return Err("negative fixture: the S1a harness steps no negative script".into());
    }
    loaded(dir, data, fixture, false)
}

/// An S1b episode or an explicitly tagged negative S1b fixture, for the paced
/// runner (S1b design §3.1). Its script may name faults and host time.
pub fn load_paced(dir: &Path, data: &Path) -> Result<Loaded> {
    let fixture = fixture::open(dir, data).map_err(|e| format!("{}: {e:?}", dir.display()))?;
    if fixture.s1b.is_none() {
        return Err(format!(
            "{:?} fixture: the paced runner runs S1b fixtures",
            fixture.manifest.kind
        ));
    }
    loaded(dir, data, fixture, true)
}

fn loaded(dir: &Path, data: &Path, fixture: Fixture, paced: bool) -> Result<Loaded> {
    let registry_path = dir.parent().unwrap_or(dir).join("comparators.json");
    let registry = compare::load_registry(&registry_path).map_err(|e| format!("{e:?}"))?;
    let registry_digest =
        sha256(&fs::read(&registry_path).map_err(|e| format!("{}: {e}", registry_path.display()))?);
    let bounded = Bounded::from_registry(&registry).map_err(|e| format!("{e:?}"))?;
    let witnesses = compare::read_lines(dir.join("witness.jsonl")).map_err(|e| format!("{e:?}"))?;
    let expected = compare::read_lines(dir.join("events.jsonl")).map_err(|e| format!("{e:?}"))?;
    let capture = fixture
        .manifest
        .data
        .iter()
        .find(|d| d.name == fixture.manifest.capture)
        .cloned()
        .ok_or("capture names no data entry")?;
    let capture_bytes = fs::read(data.join(&capture.name)).map_err(|e| e.to_string())?;
    let eof = capture.frames as i64;
    let identity = fixture.manifest.raw["arithmetic_id"]
        .as_str()
        .unwrap_or_default();
    if identity != config(&fixture, 0, 1, false, None).identity() {
        return Err(format!(
            "arithmetic_id {identity} is not this harness's scalar stream identity"
        ));
    }
    for l in fixture.script.iter().filter(|_| !paced) {
        if matches!(l.op, Op::Fault { .. } | Op::HostNs(_)) {
            return Err(format!(
                "seq {}: faults and host time belong to negative and S1b fixtures",
                l.seq
            ));
        }
    }
    Ok(Loaded {
        dir: dir.to_owned(),
        fixture,
        registry,
        registry_digest,
        bounded,
        witnesses,
        expected,
        capture,
        capture_bytes,
        eof,
    })
}

/// The fixture's tape, which names its role: `irs`, `iss` or `empty`.
pub fn role(l: &Loaded) -> &str {
    l.fixture
        .manifest
        .data
        .iter()
        .find(|d| d.format == "i16")
        .map_or("", |d| d.name.trim_end_matches(".wav"))
}

/// The engine configuration every pass starts from, trial recording off; a
/// pass sets its own trials.
pub fn config(
    fixture: &Fixture,
    start: i64,
    connect_gen: u32,
    rebuild: bool,
    unit_policy: Option<UnitPolicy>,
) -> Config {
    let l = fixture.manifest.limits;
    Config {
        history_samples: l.history_samples as u32,
        hann_cache_blocks: l.hann_cache_blocks as u32,
        slots: SLOTS,
        arithmetic: Arithmetic::Scalar,
        tones: Tones::Stream,
        start,
        connect_gen,
        rebuild,
        trials: false,
        unit_policy,
    }
}

fn capture(l: &Loaded) -> Result<TapeCapture> {
    let valid = SampleRange::new(0, l.eof).unwrap();
    let map = SampleMap {
        clock: ClockId(1),
        epochs: Epochs::default(),
        origin_sample: 0,
        origin_ns: MonoNs(0),
        rate: Rational::integer(48_000),
        rate_interval: valid,
        uncertainty_ns: 0,
        quality: StampQuality::Qualified,
        valid,
        calibration_id: 0,
    };
    let clocks = FakeClocks::new(map, ClockId(2), MonoNs(0));
    match l.capture.format.as_str() {
        "i16" => TapeCapture::open(&l.capture_bytes, l.capture.digest, clocks, StreamId(0)),
        _ => TapeCapture::open_f32(&l.capture_bytes, l.capture.digest, clocks, StreamId(0)),
    }
    .map_err(|e| format!("{}: {e:?}", l.capture.name))
}

/// The capture as samples, for isolated reads.
pub fn samples(l: &Loaded) -> Result<Vec<f32>> {
    Ok(match l.capture.format.as_str() {
        "i16" => {
            crate::fake::capture::read_wav(&l.capture_bytes)
                .map_err(|e| format!("{e:?}"))?
                .0
        }
        _ => l
            .capture_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct Mark {
    thread_ns: u64,
    process_ns: u64,
    allocations: Allocations,
    counters: WorkCounters,
}

fn snapshot(rx: &P1Rx) -> Mark {
    Mark {
        thread_ns: meter::thread_cpu_ns(),
        process_ns: meter::process_cpu_ns(),
        allocations: meter::allocations(),
        counters: *rx.counters(),
    }
}

/// What was measured while the frontier was in each period.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frontier {
    pub thread_ns: u64,
    pub process_ns: u64,
    pub allocations: Allocations,
    pub counters: WorkCounters,
    pub high_water: u64,
}

pub fn counters_delta(a: &WorkCounters, b: &WorkCounters) -> WorkCounters {
    WorkCounters {
        samples_ingested: a.samples_ingested - b.samples_ingested,
        samples_reread: a.samples_reread - b.samples_reread,
        tone_blocks_built: a.tone_blocks_built - b.tone_blocks_built,
        hann_blocks_computed: a.hann_blocks_computed - b.hann_blocks_computed,
        hann_blocks_shared: a.hann_blocks_shared - b.hann_blocks_shared,
        hann_blocks_rebuilt: a.hann_blocks_rebuilt - b.hann_blocks_rebuilt,
        cache_evictions: a.cache_evictions - b.cache_evictions,
        copies: a.copies - b.copies,
        copy_bytes: a.copy_bytes - b.copy_bytes,
        allocations: a.allocations - b.allocations,
        allocation_bytes: a.allocation_bytes - b.allocation_bytes,
        units: a.units - b.units,
        polls: a.polls - b.polls,
        precision_recomputes: a.precision_recomputes - b.precision_recomputes,
        history_high_water_samples: a.history_high_water_samples,
    }
}

pub fn counters_json(c: &WorkCounters) -> Value {
    json!({
        "samples_ingested": c.samples_ingested,
        "samples_reread": c.samples_reread,
        "tone_blocks_built": c.tone_blocks_built,
        "hann_blocks_computed": c.hann_blocks_computed,
        "hann_blocks_shared": c.hann_blocks_shared,
        "hann_blocks_rebuilt": c.hann_blocks_rebuilt,
        "cache_evictions": c.cache_evictions,
        "copies": c.copies,
        "copy_bytes": c.copy_bytes,
        "allocations": c.allocations,
        "allocation_bytes": c.allocation_bytes,
        "units": c.units,
        "polls": c.polls,
        "precision_recomputes": c.precision_recomputes,
        "history_high_water_samples": c.history_high_water_samples,
    })
}

/// A job's place in the script, for deadlines resolved after the run.
#[derive(Clone, Debug)]
pub struct JobInfo {
    pub line: usize,
    pub connect: usize,
    pub request: Option<(RequestId, &'static str)>,
    pub support_end: Option<i64>,
    pub cutoff: Option<i64>,
}

pub struct VerdictRecord {
    pub at_sample: i64,
    pub kind: &'static str,
    pub verdict: RxVerdict,
    pub outputs: Option<RxOutputs>,
    pub job: usize,
}

enum Event {
    Reset {
        at: i64,
        connect_gen: u32,
        start: i64,
    },
    Verdict(usize),
    Disposition {
        at: i64,
        d: Disposition,
    },
}

/// One run of the script through one engine.
pub struct Session {
    pub records: Vec<Record>,
    pub stages: Option<Vec<[u64; STAGES]>>,
    pub jobs: Vec<Job>,
    pub info: Vec<JobInfo>,
    pub verdicts: Vec<VerdictRecord>,
    events: Vec<Event>,
    pub last_at: i64,
    /// Before each request, the semantic state isolated reads restore.
    pub pre_states: Vec<P1State>,
    pub requests: Vec<(RxRequest, bool)>,
    pub frontier: Vec<Frontier>,
    pub thread_ns: u64,
    pub process_ns: u64,
    pub construct_ns: u64,
    pub threads_end: Option<u32>,
    pub counters: WorkCounters,
    pub storage: hfmodem_engine::p1::Storage,
    pub u_ops: BTreeMap<String, u64>,
    pub periods: usize,
    /// Engine calls made, by category; each one a metered segment.
    pub calls: [u64; ENGINE_CALLS],
}

pub fn periods(eof: i64) -> usize {
    (eof / PERIOD).max(1) as usize
}

fn period_of(sample: i64, n: usize) -> usize {
    (sample.div_euclid(PERIOD).max(0) as usize).min(n - 1)
}

struct Builder {
    jobs: Vec<Job>,
    info: Vec<JobInfo>,
    last_ingest: Option<usize>,
    last_reset: Option<usize>,
    chain: Option<usize>,
    connect: usize,
}

impl Builder {
    fn push(&mut self, kind: JobKind, release: Release, deps: Vec<usize>, info: JobInfo) -> usize {
        self.jobs.push(Job {
            kind,
            release,
            deadline_sample: 0,
            deps: deps.into_iter().collect(),
            segments: Vec::new(),
            request: info.request.map(|r| r.0),
        });
        self.info.push(info);
        self.jobs.len() - 1
    }

    fn chained(&mut self, kind: JobKind, release: Release, mut info: JobInfo) -> usize {
        info.connect = self.connect;
        let deps = self.chain.into_iter().collect();
        let j = self.push(kind, release, deps, info);
        self.chain = Some(j);
        j
    }
}

fn info(line: usize) -> JobInfo {
    JobInfo {
        line,
        connect: 0,
        request: None,
        support_end: None,
        cutoff: None,
    }
}

/// The metered run: trial recording off, as production serves.
pub fn session(
    l: &Loaded,
    rebuild: bool,
    spans: bool,
    capacity: usize,
    collect: bool,
    policy: Option<UnitPolicy>,
) -> Result<Session> {
    pass(l, rebuild, false, spans, capacity, collect, policy, None)
}

/// A pass that adds every step it makes to `units`.
pub fn inventory(
    l: &Loaded,
    rebuild: bool,
    trials: bool,
    policy: Option<UnitPolicy>,
    units: &mut Units,
) -> Result<Session> {
    let s = pass(
        l,
        rebuild,
        trials,
        false,
        SEGMENT_CAPACITY,
        false,
        policy,
        Some(units),
    )?;
    for r in &s.records {
        units.call(r.call.name(), u64::from(r.cpu_ns));
    }
    Ok(s)
}

/// A second, unreported shared run that records trial rows for the
/// comparison. Recording reads every packet pass to its end, so its cost is
/// not production's; its outputs must equal `metered`'s apart from the trial
/// fields.
pub fn recorded(
    l: &Loaded,
    metered: &Session,
    capacity: usize,
    policy: Option<UnitPolicy>,
) -> Result<Session> {
    let rows = pass(l, false, true, false, capacity, false, policy, None)?;
    let untrialled = |s: &Session| {
        let mut events = s.events(l.eof);
        for e in &mut events {
            if let Some(Value::Object(v)) = e["event"].get_mut("verdict") {
                v.remove("selected");
                v.remove("trials");
            }
        }
        events
    };
    let (a, b) = (untrialled(metered), untrialled(&rows));
    if let Some(i) = (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i)) {
        return Err(format!(
            "event {i}: the recording pass gave {:?}, the metered pass {:?}",
            b.get(i),
            a.get(i)
        ));
    }
    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
fn pass(
    l: &Loaded,
    rebuild: bool,
    trials: bool,
    spans: bool,
    capacity: usize,
    collect: bool,
    policy: Option<UnitPolicy>,
    mut units: Option<&mut Units>,
) -> Result<Session> {
    let n_periods = periods(l.eof);
    let mut meter = Meter::new(capacity, spans);
    let mut capture = capture(l)?;
    let c0 = meter::thread_cpu_ns();
    let mut rx = Counted::new(
        P1Rx::new(
            Config {
                trials,
                ..config(&l.fixture, 0, 0, rebuild, policy)
            },
            Digester::new(l.bounded.clone()),
        )
        .map_err(|f| fault("construct", f))?,
    );
    let construct_ns = meter::thread_cpu_ns() - c0;
    let requests_total = l
        .fixture
        .script
        .iter()
        .filter(|s| matches!(s.op, Op::Request(_)))
        .count();
    let mut verdicts = Vec::with_capacity(requests_total);
    let mut events = Vec::with_capacity(3 * requests_total + 2);
    let mut pre_states = Vec::new();
    let mut requests = Vec::new();
    let mut u_ops = BTreeMap::new();
    let mut b = Builder {
        jobs: Vec::new(),
        info: Vec::new(),
        last_ingest: None,
        last_reset: None,
        chain: None,
        connect: 0,
    };
    let mut buf = vec![0f32; 1 << 16];
    let mut drained = [Disposition {
        seq: 0,
        id: RequestId::new(0, 0),
        kind: DispositionKind::Cancelled,
    }; 64];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(SLOTS as usize);
    let mut frontier = vec![Frontier::default(); n_periods];
    if spans {
        work::observe_units(Some(observe));
    }
    let (mut at_period, mut eof_seen, mut last_at) = (0usize, false, 0i64);
    let start = snapshot(&rx.inner);
    let mut mark = start;
    for (li, line) in l.fixture.script.iter().enumerate() {
        let at = |what: &str| format!("seq {} ({what})", line.seq);
        last_at = line.at_sample;
        match &line.op {
            Op::Block { frames } => {
                capture.push_block(*frames);
                let block = match capture.poll(MonoNs(i64::MAX), &mut buf) {
                    CapturePoll::Block(block) => block,
                    other => return Err(format!("{}: capture gave {other:?}", at("block"))),
                };
                if block.sample_begin + i64::from(block.frame_count) != line.at_sample {
                    return Err(format!(
                        "{}: block ends at {}",
                        at("block"),
                        block.sample_begin + i64::from(block.frame_count)
                    ));
                }
                let deps = b.last_ingest.into_iter().chain(b.last_reset).collect();
                let j = b.push(
                    JobKind::Ingest,
                    Release::Sample(line.at_sample),
                    deps,
                    info(li),
                );
                b.last_ingest = Some(j);
                let pcm = &buf[..block.frame_count as usize];
                meter
                    .call(Call::Ingest, j, at_period, || rx.ingest(&block, pcm))?
                    .map_err(|f| fault(&at("ingest"), f))?;
                let p = period_of(line.at_sample, n_periods);
                if p != at_period {
                    let now = snapshot(&rx.inner);
                    close(&mut frontier[at_period], &mark, &now);
                    mark = now;
                    at_period = p;
                }
            }
            Op::Request(req) => {
                if collect {
                    pre_states.push(rx.state().clone());
                    requests.push((req.clone(), eof_seen));
                }
                let mut i = info(li);
                i.request = Some((req.id, outputs::params_kind(&req.params)));
                i.support_end = Some(req.support.end());
                i.cutoff = Some(req.cutoff_sample);
                let j = b.chained(JobKind::Request, Release::Sample(req.release_sample), i);
                meter
                    .call(Call::Submit, j, at_period, || rx.submit(req))?
                    .map_err(|f| fault(&at("submit"), f))?;
                queue.push_back(j);
            }
            Op::Commit(id) | Op::Cancel(id) => {
                let (call, what) = match line.op {
                    Op::Commit(_) => (Call::Commit, "commit"),
                    _ => (Call::Cancel, "cancel"),
                };
                let j = b.chained(JobKind::State, Release::Sample(line.at_sample), info(li));
                let d = meter
                    .call(call, j, at_period, || match call {
                        Call::Commit => rx.commit(*id),
                        _ => rx.cancel(*id),
                    })?
                    .map_err(|f| fault(&at(what), f))?;
                events.push(Event::Disposition {
                    at: line.at_sample,
                    d,
                });
            }
            Op::ClearMemory => {
                let j = b.chained(JobKind::State, Release::Sample(line.at_sample), info(li));
                meter
                    .call(Call::ClearMemory, j, at_period, || rx.clear_memory())?
                    .map_err(|f| fault(&at("clear_memory"), f))?;
            }
            Op::Reset { connect_gen, start } => {
                let deps = (0..b.jobs.len()).collect();
                b.connect += 1;
                let mut i = info(li);
                i.connect = b.connect;
                let j = b.push(JobKind::Reset, Release::Sample(line.at_sample), deps, i);
                b.last_reset = Some(j);
                b.chain = Some(j);
                meter
                    .call(Call::Reset, j, at_period, || rx.reset(*connect_gen, *start))?
                    .map_err(|f| fault(&at("reset"), f))?;
                let n = meter.call(Call::Drain, j, at_period, || {
                    rx.drain_dispositions(&mut drained)
                })?;
                events.push(Event::Reset {
                    at: line.at_sample,
                    connect_gen: *connect_gen,
                    start: *start,
                });
                for d in &drained[..n] {
                    events.push(Event::Disposition {
                        at: line.at_sample,
                        d: *d,
                    });
                }
            }
            Op::UOp { name, .. } => *u_ops.entry(name.clone()).or_default() += 1,
            Op::Eof { final_sample } => {
                match capture.poll(MonoNs(i64::MAX), &mut buf) {
                    CapturePoll::Eof { final_sample: f } if f == *final_sample => {}
                    other => return Err(format!("{}: capture gave {other:?}", at("eof"))),
                }
                let deps = b.last_ingest.into_iter().collect();
                let j = b.push(
                    JobKind::Finish,
                    Release::Sample(*final_sample),
                    deps,
                    info(li),
                );
                meter
                    .call(Call::Finish, j, at_period, || rx.finish(*final_sample))?
                    .map_err(|f| fault(&at("finish"), f))?;
                eof_seen = true;
            }
            Op::Fault { .. } | Op::HostNs(_) => unreachable!("refused at load"),
        }
        // Each read steps to its verdict before the script advances, since
        // the script's next line may dispose of it (S1b §2.6). The model,
        // not this call order, interleaves its steps with ingest.
        while let Some(&j) = queue.front() {
            let from = (
                rx.inner.checkpoint(),
                rx.inner.counters().polls,
                meter::monotonic_ns(),
            );
            let outcome = meter
                .call(Call::Step, j, at_period, || rx.step())?
                .map_err(|f| fault(&at("step"), f))?;
            if let Some(units) = units.as_deref_mut() {
                let (at, polls, wall) = from;
                units.step(Step {
                    kind: b.info[j].request.unwrap().1,
                    from: at,
                    to: rx.inner.checkpoint(),
                    cpu_ns: u64::from(meter.records.last().unwrap().cpu_ns),
                    wall_ns: meter::monotonic_ns() - wall,
                    polls: rx.inner.counters().polls - polls,
                });
            }
            match outcome {
                StepOutcome::Verdict(v) => {
                    queue.pop_front();
                    let kind = b.info[j].request.unwrap().1;
                    let r = b.push(
                        JobKind::Release,
                        Release::Completion(j),
                        vec![j],
                        JobInfo {
                            request: b.info[j].request,
                            ..b.info[j].clone()
                        },
                    );
                    verdicts.push(VerdictRecord {
                        at_sample: line.at_sample,
                        kind,
                        outputs: rx.outputs(v.outputs).cloned(),
                        verdict: v,
                        job: j,
                    });
                    let o = verdicts.last().unwrap().verdict.outputs;
                    meter.call(Call::Release, r, at_period, || rx.release(o))?;
                    events.push(Event::Verdict(verdicts.len() - 1));
                }
                StepOutcome::Yielded => {}
                StepOutcome::WaitingForSupport { .. } => break,
                StepOutcome::Idle => {
                    return Err(format!("{}: idle with a queued request", at("step")));
                }
            }
        }
    }
    let end = snapshot(&rx.inner);
    close(&mut frontier[at_period], &mark, &end);
    work::observe_units(None);
    if !queue.is_empty() {
        return Err(format!("{} requests never served", queue.len()));
    }
    if !eof_seen {
        return Err("the script has no eof".into());
    }
    let threads_end = meter::threads();
    check_metered(&meter.records, &rx.calls)?;
    let Builder { mut jobs, info, .. } = b;
    for r in &meter.records {
        jobs[r.job as usize].segments.push(u64::from(r.cpu_ns));
    }
    resolve(&mut jobs, &info, l)?;
    Ok(Session {
        records: meter.records,
        stages: meter.stages,
        jobs,
        info,
        verdicts,
        events,
        last_at,
        pre_states,
        requests,
        frontier,
        thread_ns: end.thread_ns - start.thread_ns,
        process_ns: end.process_ns - start.process_ns,
        construct_ns,
        threads_end,
        counters: *rx.inner.counters(),
        storage: rx.inner.storage(),
        calls: rx.calls,
        u_ops,
        periods: n_periods,
    })
}

/// getrusage counts microseconds, so each period's process CPU is read to a
/// microsecond either way.
pub const PROCESS_RESOLUTION_NS: i64 = 1000;

/// Process less thread CPU; a deficit inside the process clock's resolution is
/// reading error and reported as zero, a larger one as measured.
fn unattributed(f: &Frontier) -> i64 {
    let d = f.process_ns as i64 - f.thread_ns as i64;
    if (-PROCESS_RESOLUTION_NS..0).contains(&d) {
        0
    } else {
        d
    }
}

fn close(f: &mut Frontier, from: &Mark, to: &Mark) {
    f.thread_ns += to.thread_ns - from.thread_ns;
    f.process_ns += to.process_ns - from.process_ns;
    let a = to.allocations.since(from.allocations);
    f.allocations.count += a.count;
    f.allocations.bytes += a.bytes;
    let c = counters_delta(&to.counters, &from.counters);
    f.counters.absorb(&c);
    f.high_water = to.counters.history_high_water_samples;
}

/// Deadlines and ingest dependencies, from the whole script (§5.3's table).
pub fn resolve(jobs: &mut [Job], info: &[JobInfo], l: &Loaded) -> Result<()> {
    let horizon = l.fixture.manifest.horizon_sample;
    let eof = l.eof;
    let requests: Vec<(usize, usize, i64)> = info
        .iter()
        .enumerate()
        .filter(|(j, _)| jobs[*j].kind == JobKind::Request)
        .map(|(_, i)| (i.line, i.connect, i.cutoff.unwrap()))
        .collect();
    let resets: Vec<(usize, i64)> = info
        .iter()
        .enumerate()
        .filter(|(j, _)| jobs[*j].kind == JobKind::Reset)
        .map(|(_, i)| (i.line, l.fixture.script[i.line].at_sample))
        .collect();
    let ingests: Vec<(i64, usize)> = (0..jobs.len())
        .filter(|&j| jobs[j].kind == JobKind::Ingest)
        .map(|j| (l.fixture.script[info[j].line].at_sample, j))
        .collect();
    let next_cutoff = |line: usize, connect: Option<usize>| {
        requests
            .iter()
            .find(|(rl, c, _)| *rl > line && connect.is_none_or(|k| k == *c))
            .map(|r| r.2)
    };
    let connect_end = |line: usize| {
        resets
            .iter()
            .find(|(rl, _)| *rl > line)
            .map_or(horizon, |r| r.1)
    };
    for (k, &(end, j)) in ingests.iter().enumerate() {
        jobs[j].deadline_sample = ingests.get(k + 1).map_or(eof + KEEP_UP, |n| n.0);
        debug_assert!(end <= jobs[j].deadline_sample);
    }
    for j in 0..jobs.len() {
        let i = &info[j];
        jobs[j].deadline_sample = match jobs[j].kind {
            JobKind::Ingest => continue,
            JobKind::Reset => next_cutoff(i.line, None).unwrap_or(horizon),
            JobKind::Release => next_cutoff(i.line, None).unwrap_or(horizon),
            JobKind::Request => {
                let end = i.support_end.unwrap();
                if end > 0 {
                    let k = ingests.partition_point(|x| x.0 < end);
                    if let Some(&(_, ingest)) = ingests.get(k).or(ingests.last()) {
                        jobs[j].deps.push(ingest);
                    }
                }
                i.cutoff.unwrap()
            }
            JobKind::State => {
                next_cutoff(i.line, Some(i.connect)).unwrap_or_else(|| connect_end(i.line))
            }
            JobKind::Finish => eof + KEEP_UP,
        };
    }
    Ok(())
}

/// Expected events of the tags an S1a run produces, renumbered; the rest
/// (emissions the session keyed on paper) counted by tag.
pub fn s1a_expected(expected: &[Value]) -> (Vec<Value>, BTreeMap<String, u64>) {
    let mut kept = Vec::new();
    let mut excluded = BTreeMap::new();
    for e in expected {
        let tag = e["event"]
            .as_object()
            .and_then(|o| o.keys().next())
            .cloned()
            .unwrap_or_default();
        if matches!(
            tag.as_str(),
            "verdict" | "disposition" | "reset" | "eof_drained"
        ) {
            let mut e = e.clone();
            e["seq"] = json!(kept.len());
            kept.push(e);
        } else {
            *excluded.entry(tag).or_default() += 1;
        }
    }
    (kept, excluded)
}

impl Session {
    pub fn events(&self, eof: i64) -> Vec<Value> {
        let mut out: Vec<Value> = self
            .events
            .iter()
            .map(|e| match e {
                Event::Reset {
                    at,
                    connect_gen,
                    start,
                } => (*at, json!({"reset": {"connect_gen": connect_gen, "start": start}})),
                Event::Verdict(i) => {
                    let v = &self.verdicts[*i];
                    (
                        v.at_sample,
                        json!({"verdict": outputs::verdict_json(&v.verdict, v.kind, v.outputs.as_ref())}),
                    )
                }
                Event::Disposition { at, d } => (
                    *at,
                    json!({"disposition": {
                        "id": {"connect_gen": d.id.connect_gen(), "ordinal": d.id.ordinal()},
                        "kind": match d.kind {
                            DispositionKind::Committed => "committed",
                            DispositionKind::Cancelled => "cancelled",
                        },
                    }}),
                ),
            })
            .chain([(self.last_at.max(eof), json!({"eof_drained": {"final_sample": eof}}))])
            .enumerate()
            .map(|(seq, (at, event))| json!({"seq": seq, "at_sample": at, "event": event}))
            .collect();
        out.shrink_to_fit();
        out
    }
}

/// The CPU2 model's view of a session: periods, gates, traces.
pub struct Analysis {
    pub dispatch: (u64, u64),
    /// The verdict's schedule and gates: ties by release, S1's definition.
    pub schedule: Schedule,
    pub gates: model::Gates,
    /// The same calls with ties first in, first out by latest move to ready,
    /// reported beside the verdict's until gate (b) is settled.
    pub ready_fifo: model::Gates,
    pub periods: Vec<Value>,
    pub compute: Vec<u64>,
    pub worst_period: usize,
    pub trace: Vec<Value>,
    pub residual: Value,
}

pub fn analyse(l: &Loaded, s: &Session, dispatch: (u64, u64)) -> Result<Analysis> {
    let simulate = |tie| model::simulate(&s.jobs, dispatch.0, tie).map_err(|e| format!("{e:?}"));
    let horizon = l.fixture.manifest.horizon_sample;
    let schedule = simulate(TieBreak::Release)?;
    let gates = model::gates(&s.jobs, &schedule, horizon);
    let ready_fifo = model::gates(&s.jobs, &simulate(TieBreak::ReadyFifo)?, horizon);
    let n = s.periods;
    let period_tick = model::ticks(PERIOD);
    let tick_period = |t: i64| ((t.div_euclid(period_tick)).max(0) as usize).min(n - 1);
    // The k-th executed segment of a job is its k-th record.
    let mut per_job: Vec<Vec<usize>> = vec![Vec::new(); s.jobs.len()];
    for (i, r) in s.records.iter().enumerate() {
        per_job[r.job as usize].push(i);
    }
    let mut taken = vec![0usize; s.jobs.len()];
    let mut record_period = vec![0usize; s.records.len()];
    let mut executed_record = Vec::with_capacity(schedule.executed.len());
    for e in &schedule.executed {
        let i = per_job[e.job][taken[e.job]];
        taken[e.job] += 1;
        record_period[i] = tick_period(e.start);
        executed_record.push(i);
    }
    let mut calls = vec![0u64; n];
    let mut issued = vec![0u64; n];
    let mut by_call = vec![BTreeMap::<&str, u64>::new(); n];
    let mut by_kind = vec![BTreeMap::<&str, u64>::new(); n];
    let mut stages = vec![[0u64; STAGES]; n];
    let mut engine_allocs = vec![Allocations::default(); n];
    for (i, r) in s.records.iter().enumerate() {
        let p = record_period[i];
        let cpu = u64::from(r.cpu_ns);
        calls[p] += cpu;
        issued[r.frontier_period as usize] += cpu;
        *by_call[p].entry(r.call.name()).or_default() += cpu;
        if let Some((_, kind)) = s.info[r.job as usize].request {
            *by_kind[p].entry(kind).or_default() += cpu;
        }
        if let Some(st) = &s.stages {
            for (k, ns) in st[i].iter().enumerate() {
                stages[p][k] += ns;
            }
        }
        let a = &mut engine_allocs[r.frontier_period as usize];
        a.count += u64::from(r.allocations);
        a.bytes += r.allocated_bytes;
    }
    let mut compute = vec![0u64; n];
    let mut rows = Vec::with_capacity(n);
    for p in 0..n {
        let f = &s.frontier[p];
        let remainder = f
            .thread_ns
            .checked_sub(issued[p])
            .ok_or(format!("period {p}: calls exceed thread CPU"))?;
        compute[p] = calls[p] + remainder;
        let end_tick = if p + 1 == n {
            model::ticks(l.eof.max(PERIOD * n as i64))
        } else {
            period_tick * (p as i64 + 1)
        };
        let mut row = json!({
            "period": p,
            "samples": [PERIOD * p as i64, if p + 1 == n { l.eof } else { PERIOD * (p as i64 + 1) }],
            "compute_ns": compute[p],
            "calls_ns": calls[p],
            "harness_remainder_ns": remainder,
            "unattributed_ns": unattributed(f),
            "by_category_ns": by_call[p],
            "by_kind_ns": by_kind[p],
            "counters": counters_json(&f.counters),
            "allocations": {
                "engine": {"count": engine_allocs[p].count, "bytes": engine_allocs[p].bytes},
                "process": {"count": f.allocations.count, "bytes": f.allocations.bytes},
            },
            "history_high_water_samples": f.high_water,
            "debt_ns": model::ns(model::debt(&schedule, end_tick)),
        });
        if s.stages.is_some() {
            row["stages_ns"] = json!(
                work::STAGES
                    .iter()
                    .zip(stages[p])
                    .map(|(k, v)| (k.to_string(), json!(v)))
                    .collect::<serde_json::Map<_, _>>()
            );
        }
        rows.push(row);
    }
    let worst_period = (0..n)
        .max_by_key(|&p| (compute[p], std::cmp::Reverse(p)))
        .unwrap();
    let trace = schedule
        .executed
        .iter()
        .zip(&executed_record)
        .filter(|(e, _)| tick_period(e.start) == worst_period)
        .map(|(e, &i)| {
            let job = &s.jobs[e.job];
            let request = s.info[e.job].request;
            json!({
                "job": e.job,
                "job_kind": job.kind.name(),
                "call": s.records[i].call.name(),
                "request": request.map(|(id, kind)| json!({
                    "id": {"connect_gen": id.connect_gen(), "ordinal": id.ordinal()},
                    "kind": kind,
                })),
                "start_ns": model::ns(e.start),
                "end_ns": model::ns(e.end),
                "cpu_ns": e.cpu_ns,
                "ready_age_ns": model::ns(e.ready_age),
                "release_ns": model::ns(schedule.release[e.job]),
                "deadline_ns": model::ns(model::ticks(job.deadline_sample)),
            })
        })
        .collect();
    Ok(Analysis {
        dispatch,
        residual: residual(s, &schedule),
        schedule,
        gates,
        ready_fifo,
        periods: rows,
        compute,
        worst_period,
        trace,
    })
}

/// §5.3's final-support residual per kind, against the P1 CS 8 ms, packet
/// 12 ms and combined 36 ms targets; reported, not gated. A request is
/// released at or after its last support sample, so all its CPU is residual;
/// completion is also given from its last sample and from its release, since
/// the r5 replay releases many reads long after their support ends.
fn residual(s: &Session, schedule: &Schedule) -> Value {
    let mut by: BTreeMap<&str, (u64, i64, i64, i64)> = BTreeMap::new();
    for v in &s.verdicts {
        let j = v.job;
        let kind = match &v.outputs {
            Some(RxOutputs::Packet {
                packet: Some(p), ..
            }) if p.start.is_none() => "packet_combined",
            _ => v.kind,
        };
        let cpu: i64 = s.jobs[j]
            .segments
            .iter()
            .map(|&c| (c + schedule.dispatch_ns) as i64 * model::TICKS_PER_NS)
            .sum();
        let after = schedule.finish[j] - model::ticks(s.info[j].support_end.unwrap());
        let released = schedule.finish[j] - schedule.release[j];
        let e = by.entry(kind).or_default();
        e.0 += 1;
        e.1 = e.1.max(cpu);
        e.2 = e.2.max(after);
        e.3 = e.3.max(released);
    }
    let target = |k: &str| match k {
        "control" => Some(8),
        "packet" => Some(12),
        "packet_combined" => Some(36),
        _ => None,
    };
    by.into_iter()
        .map(|(k, (n, cpu, after, released))| {
            (
                k.to_string(),
                json!({
                    "count": n,
                    "max_cpu_ms": model::ns(cpu) / 1e6,
                    "max_completion_after_support_ms": model::ns(after) / 1e6,
                    "max_completion_after_release_ms": model::ns(released) / 1e6,
                    "target_ms": target(k),
                }),
            )
        })
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// Gates (a)–(e) under both tie-breaks, the verdict's named.
pub fn cpu2_json(a: &Analysis, s: &Session) -> Value {
    json!({
        "verdict_tie_break": a.schedule.tie_break.name(),
        (TieBreak::Release.name()): gates_json(&a.gates, s),
        (TieBreak::ReadyFifo.name()): gates_json(&a.ready_fifo, s),
    })
}

fn gates_json(g: &model::Gates, s: &Session) -> Value {
    let gate = |x: &model::Gate| {
        json!({
            "pass": x.pass,
            "worst_ns": model::ns(x.worst),
            "job": x.job,
        })
    };
    let mut ready_age = gate(&g.ready_age);
    if let Some(j) = g.ready_age.job {
        ready_age["job_kind"] = json!(s.jobs[j].kind.name());
        ready_age["request_kind"] = json!(s.info[j].request.map(|r| r.1));
    }
    ready_age["waits_over_2ms_by_kind"] = JobKind::ALL
        .iter()
        .map(|k| (k.name().to_string(), json!(g.long_waits[*k as usize])))
        .collect::<serde_json::Map<_, _>>()
        .into();
    json!({
        "a_segment_le_2ms": gate(&g.segment),
        "b_ready_age_le_2ms": ready_age,
        "c_no_late_finish": {
            "pass": g.deadline.pass,
            "worst_lateness_ns": model::ns(g.deadline.worst),
            "job": g.deadline.job,
            "late_jobs": g.late_jobs,
        },
        "d_processor_demand": {
            "pass": g.demand.pass,
            "worst_excess_ns": model::ns(g.demand.worst_excess),
            "window_ns": g.demand.window.map(|(r, d)| [model::ns(r), model::ns(d)]),
        },
        "e_unfinished_at_horizon": {
            "pass": g.horizon.pass,
            "unfinished_ns": model::ns(g.horizon.worst),
        },
    })
}

/// Requests whose verdict bits differ from the shared run's.
pub fn bits_against(shared: &Session, other: &[(RequestId, Digest)]) -> Value {
    let reference: BTreeMap<RequestId, Digest> = shared
        .verdicts
        .iter()
        .map(|v| (v.verdict.id, v.verdict.bits_digest))
        .collect();
    let differing: Vec<Value> = other
        .iter()
        .filter(|(id, d)| reference.get(id) != Some(d))
        .map(|(id, d)| {
            json!({
                "id": {"connect_gen": id.connect_gen(), "ordinal": id.ordinal()},
                "bits_digest": to_hex(d),
                "shared": reference.get(id).map(to_hex),
            })
        })
        .collect();
    json!({
        "requests": other.len(),
        "equal_to_shared": differing.is_empty() && other.len() == reference.len(),
        "differing": differing,
    })
}

pub fn block(seq: u64, begin: i64, frames: usize, gap: Gap, l: &Loaded) -> CaptureBlock {
    CaptureBlock {
        block_seq: seq,
        stream: StreamId(0),
        sample_begin: begin,
        frame_count: frames as u32,
        source_channels: l.capture.channels,
        channel: 0,
        format: if l.capture.format == "i16" {
            SampleFormat::I16
        } else {
            SampleFormat::F32
        },
        adc_begin_ns: None,
        adc_end_ns: None,
        capture_uncertainty_ns: None,
        stamp_quality: StampQuality::Unknown,
        callback_entry_ns: MonoNs(0),
        delivery_publish_ns: MonoNs(0),
        epochs: Epochs::default(),
        gap_before: gap,
        status: 0,
    }
}

fn shifted(r: &RxRequest, id: RequestId, by: i64) -> RxRequest {
    let s = |x: SampleRange| SampleRange::new(x.begin() + by, x.end() + by).unwrap();
    RxRequest {
        id,
        support: s(r.support),
        valid: s(r.valid),
        release_sample: r.release_sample + by,
        cutoff_sample: r.cutoff_sample + by,
        ..r.clone()
    }
}

/// An isolated request's calls, cold and warm: construction and the reset
/// between, then each pass's ingest blocks, submit, release and steps, of
/// which there are at most one per poll and the one that ends the read.
fn arena(samples: i64, polls: u64) -> usize {
    let blocks = (samples.max(0) as u64).div_ceil(BLOCK as u64);
    (2 + 2 * (blocks + 2 + polls + 1)) as usize
}

/// One isolated execution's metered calls, by category.
fn costs(records: &[Record]) -> Value {
    let mut by = BTreeMap::<&str, u64>::new();
    for r in records {
        *by.entry(r.call.name()).or_default() += u64::from(r.cpu_ns);
    }
    let total: u64 = by.values().sum();
    json!({"total_ns": total, "by_call_ns": by})
}

pub type Bits = Vec<(RequestId, Digest)>;

/// §5.1 isolated: each request alone, on a fresh engine (cold) and again on
/// that engine after `reset` (warm), its pre-request state restored outside
/// the timed calls.
/// The samples an engine holds to serve `req` alone: from the 4096 edge at or
/// below its first valid sample to its support's end, sized in `Config`.
fn alone(l: &Loaded, req: &RxRequest, policy: Option<UnitPolicy>) -> Result<(i64, i64, Config)> {
    let valid = SampleRange::new(
        req.valid.begin().max(req.support.begin()),
        req.valid
            .end()
            .min(req.support.end())
            .max(req.valid.begin().max(req.support.begin())),
    )
    .unwrap();
    let first = if valid.is_empty() {
        req.support.begin()
    } else {
        valid.begin()
    };
    let start = first.max(0).div_euclid(4096) * 4096;
    let end = req.support.end().min(l.eof);
    if req.support.end() > l.eof {
        return Err(format!(
            "{:?}: support past EOF has no isolated warm run",
            req.id
        ));
    }
    let span = (end - start).max(1);
    let mut c = config(&l.fixture, start, 1, false, policy);
    c.history_samples = (span as u64).div_ceil(4096) as u32 * 4096;
    Ok((start, end, c))
}

/// Synchronous cleanup with a read in flight (S1b design §2.5): for each
/// kind's longest read alone, `cancel` and `reset` metered after 1/16, 2/16
/// ... 15/16 of its polls, each on a fresh engine stepping one poll at a time.
pub fn cleanup(l: &Loaded, reference: &Session, units: &mut Units) -> Result<()> {
    let pcm = samples(l)?;
    let mut longest = BTreeMap::<&str, (u64, usize)>::new();
    for (i, (req, _)) in reference.requests.iter().enumerate() {
        let Some(v) = reference.verdicts.iter().find(|v| v.verdict.id == req.id) else {
            continue;
        };
        let polls = v.verdict.counters.polls;
        let entry = longest.entry(req.params.kind().name()).or_default();
        if polls > entry.0 && req.support.end() <= l.eof {
            *entry = (polls, i);
        }
    }
    for (polls, i) in longest.into_values() {
        let (req, state) = (&reference.requests[i].0, &reference.pre_states[i]);
        let (start, end, c) = alone(l, req, Some(UnitPolicy::ONE_POLL))?;
        for sixteenth in 1..16 {
            for call in ["cancel_in_flight", "reset_in_flight"] {
                let mut rx = P1Rx::new(c, Digester::new(l.bounded.clone()))
                    .map_err(|f| fault("cleanup", f))?;
                rx.restore(state.clone());
                for (seq, at) in (start..end).step_by(BLOCK as usize).enumerate() {
                    let n = BLOCK.min(end - at) as usize;
                    let b = block(seq as u64, at, n, Gap::None, l);
                    rx.ingest(&b, &pcm[at as usize..at as usize + n])
                        .map_err(|f| fault("cleanup ingest", f))?;
                }
                let r = shifted(req, RequestId::new(1, 0), 0);
                rx.submit(&r).map_err(|f| fault("cleanup submit", f))?;
                let mut in_flight = true;
                for _ in 0..(polls * sixteenth / 16).max(1) {
                    in_flight &=
                        rx.step().map_err(|f| fault("cleanup step", f))? == StepOutcome::Yielded;
                }
                if !in_flight {
                    continue;
                }
                let c0 = meter::thread_cpu_ns();
                match call {
                    "cancel_in_flight" => rx.cancel(r.id).map(drop),
                    _ => rx.reset(2, end),
                }
                .map_err(|f| fault(call, f))?;
                units.call(call, meter::thread_cpu_ns() - c0);
            }
        }
    }
    Ok(())
}

pub fn isolated(
    l: &Loaded,
    reference: &Session,
    policy: Option<UnitPolicy>,
) -> Result<(Vec<Value>, Bits, Bits)> {
    isolated_observe(l, reference, policy, |_, _, _| {})
}

// The integration test includes this module with cfg(test), so numeric parity
// can observe outputs outside every metered engine call without changing the
// published harness API or its measurements.
#[cfg(test)]
pub fn isolated_observed(
    l: &Loaded,
    reference: &Session,
    policy: Option<UnitPolicy>,
    observe: impl FnMut(RequestId, bool, Option<&RxOutputs>),
) -> Result<(Vec<Value>, Bits, Bits)> {
    isolated_observe(l, reference, policy, observe)
}

fn isolated_observe(
    l: &Loaded,
    reference: &Session,
    policy: Option<UnitPolicy>,
    mut observe: impl FnMut(RequestId, bool, Option<&RxOutputs>),
) -> Result<(Vec<Value>, Bits, Bits)> {
    let pcm = samples(l)?;
    let mut rows = Vec::with_capacity(reference.requests.len());
    let (mut cold_bits, mut warm_bits) = (Vec::new(), Vec::new());
    for ((req, after_eof), state) in reference.requests.iter().zip(&reference.pre_states) {
        let (start, end, c) = alone(l, req, policy)?;
        let polls = reference
            .verdicts
            .iter()
            .find(|v| v.verdict.id == req.id)
            .map_or(0, |v| v.verdict.counters.polls);
        let mut meter = Meter::new(arena(end - start, polls), false);
        let mut rx = Counted::new(
            meter
                .call(Call::Construct, 0, 0, || {
                    P1Rx::new(c, Digester::new(l.bounded.clone()))
                })?
                .map_err(|f| fault("isolated construct", f))?,
        );
        let mut seq = 0u64;
        let mut run =
            |rx: &mut Counted<P1Rx>, meter: &mut Meter, by: i64, connect: u32| -> Result<Digest> {
                rx.restore(state.clone());
                let mut at = start;
                while at < end {
                    let n = BLOCK.min(end - at) as usize;
                    // The warm stream resumes past the cold one's end.
                    let gap = if at == start && by > 0 {
                        Gap::Known((start + by - end) as u64)
                    } else {
                        Gap::None
                    };
                    let b = block(seq, at + by, n, gap, l);
                    let samples = &pcm[at as usize..at as usize + n];
                    meter
                        .call(Call::Ingest, 0, 0, || rx.ingest(&b, samples))?
                        .map_err(|f| fault("isolated ingest", f))?;
                    seq += 1;
                    at += n as i64;
                }
                let r = shifted(req, RequestId::new(connect, 0), by);
                meter
                    .call(Call::Submit, 0, 0, || rx.submit(&r))?
                    .map_err(|f| fault("isolated submit", f))?;
                loop {
                    match meter
                        .call(Call::Step, 0, 0, || rx.step())?
                        .map_err(|f| fault("isolated step", f))?
                    {
                        StepOutcome::Verdict(v) => {
                            observe(req.id, by != 0, rx.outputs(v.outputs));
                            meter.call(Call::Release, 0, 0, || rx.release(v.outputs))?;
                            return Ok(v.bits_digest);
                        }
                        StepOutcome::Yielded => {}
                        other => return Err(format!("{:?}: isolated step gave {other:?}", req.id)),
                    }
                }
            };
        cold_bits.push((req.id, run(&mut rx, &mut meter, 0, 1)?));
        let cold = meter.records.len();
        let by = SHIFT * ((end - start + SHIFT - 1) / SHIFT).max(1);
        meter
            .call(Call::Reset, 0, 0, || rx.reset(2, start + by))?
            .map_err(|f| fault("isolated reset", f))?;
        warm_bits.push((req.id, run(&mut rx, &mut meter, by, 2)?));
        check_metered(&meter.records, &rx.calls)?;
        rows.push(json!({
            "id": {"connect_gen": req.id.connect_gen(), "ordinal": req.id.ordinal()},
            "kind": outputs::params_kind(&req.params),
            "after_eof": after_eof,
            "samples": [start, end],
            "cold": costs(&meter.records[..cold]),
            "warm": costs(&meter.records[cold..]),
        }));
    }
    Ok((rows, cold_bits, warm_bits))
}
