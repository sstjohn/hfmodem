// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The coordinator (S1b design §3.1): preflight, a fresh set of threads and
//! receiver for each episode before its future host origin, the join, and
//! the comparison afterwards. It is parked while an episode runs.
//!
//! Threads present in B7: preparation (CPU2), callback (CPU3) and collection
//! (CPU0). The key log (CPU1) arrives with the key fakes (B8).
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
};

use hfmodem_engine::{
    boundary::{
        CaptureBlock, Digest, MonoNs, OpportunityId, OutputsRef, PLAN_ROWS_MAX, PlanRow, RequestId,
        RxStatus, SampleMap, WaveformId,
    },
    p1::{P1Rx, UnitPolicy},
};
use hfmodem_s1::{
    bounds::{self, Bootstrap, Frozen, ReadyMeasured, Refusal, Run},
    digest::{sha256, to_hex},
    fixture,
    harness::{self, Loaded, SEGMENT_CAPACITY},
    meter,
    model::TieBreak,
    outputs::Digester,
    provenance,
};
use serde_json::{Value, json};

use crate::{
    callback::{Callback, CallbackReport},
    campaign::{self, Campaign, Coverage, Episode},
    channel::{Receiver, Record, channel},
    edf::{CAUSES, Kind, Spec},
    pace::{self, Due},
    plan::{self, Plan, SetPlan, Work},
    platform::{self, ThreadFacts, Waiter, Waker},
    ready::{BUILD_UNITS_MAX, Handle, PUBLISH_UNITS_MAX, READY_SET_K, ReadFacts, SetRing, Witness},
    trace::{Tag, Trace},
    worker::{Block, Budget, Engine, Io, RealHost, Report, Walk, Worker},
};

pub type Result<T> = std::result::Result<T, String>;

/// How far ahead of the coordinator's clock the host origin is set: room to
/// lower the plan and start every thread before sample zero is due.
pub const ORIGIN_LEAD_NS: i64 = 1_000_000_000;
pub const TRACE_SLOTS: u32 = 1 << 16;
pub const CAPTURE_SLOTS: u32 = 1 << 12;
const TRANSPORT_SAMPLES: usize = 10_000;

#[derive(Clone, Debug)]
pub struct Options {
    pub fixture: PathBuf,
    pub data: PathBuf,
    pub campaign: PathBuf,
    pub out: PathBuf,
    /// Semantics only: missing bounds read `Missing`, and no timing evidence.
    pub diagnostic: bool,
    pub tie: TieBreak,
}

/// What one episode left behind.
pub struct EpisodeRun {
    pub episode: Episode,
    pub origin_ns: i64,
    pub capture_map: SampleMap,
    pub plan: Arc<Plan>,
    pub report: Report,
    pub callback: CallbackReport,
    pub traces: Vec<Trace>,
    pub threads: Vec<(&'static str, ThreadFacts)>,
    /// The receiver's construction, outside the episode: thread CPU and wall ns.
    pub construct: (u64, i64),
}

fn refusal(r: Refusal) -> String {
    match r {
        Refusal::Incomplete(m) => format!("incomplete before timing: {}", m.join(", ")),
        Refusal::Invalid(e) => format!("invalid bounds: {e}"),
    }
}

/// One record type's send and receive on one thread: the transport's own
/// copy and atomic cost (§3.1), thread CPU per pair, p99.9 and maximum.
pub fn transport_cost<R: Record>(r: R) -> (u64, u64) {
    let (mut tx, mut rx): (_, Receiver<R>) = channel(1);
    let mut samples = Vec::with_capacity(TRANSPORT_SAMPLES);
    for _ in 0..TRANSPORT_SAMPLES {
        let t0 = meter::thread_cpu_ns();
        tx.send(&r).unwrap();
        let _ = rx.recv().unwrap();
        samples.push(meter::thread_cpu_ns() - t0);
    }
    samples.sort_unstable();
    let p999 = samples[(samples.len() * 999).div_ceil(1000) - 1];
    (p999, *samples.last().unwrap())
}

struct Start {
    plan: Arc<Plan>,
    peer: Waker,
}

pub type Ready = (&'static str, Option<Waker>);

/// A thread's report that it is ready for the origin. Dropped unsent, as on
/// an early error or a panic's unwind, it reports the thread failed, so the
/// coordinator never waits on a thread that will not come.
pub struct Announce {
    name: &'static str,
    tx: Option<mpsc::Sender<Ready>>,
}

impl Announce {
    pub fn new(name: &'static str, tx: mpsc::Sender<Ready>) -> Self {
        Self { name, tx: Some(tx) }
    }

    pub fn ready(mut self, waker: Waker) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send((self.name, Some(waker)));
        }
    }
}

impl Drop for Announce {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send((self.name, None));
        }
    }
}

/// Each of `n` threads' wakers, or why one will never be ready.
pub fn gather(rx: &mpsc::Receiver<Ready>, n: usize) -> Result<BTreeMap<&'static str, Waker>> {
    let mut wakers = BTreeMap::new();
    for _ in 0..n {
        match rx.recv() {
            Ok((name, Some(w))) => {
                wakers.insert(name, w);
            }
            Ok((name, None)) => return Err(format!("{name} failed before the origin")),
            Err(_) => return Err("a thread ended before the origin".into()),
        }
    }
    Ok(wakers)
}

fn spawn<T: Send + 'static>(
    name: &str,
    f: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<thread::JoinHandle<Result<T>>> {
    thread::Builder::new()
        .name(name.into())
        .spawn(f)
        .map_err(|e| format!("{name}: {e}"))
}

fn joined<T>(h: thread::JoinHandle<Result<T>>, name: &str) -> Result<T> {
    h.join().map_err(|_| format!("{name} panicked"))?
}

/// One episode on fresh threads and a fresh receiver.
pub fn episode(
    l: &Arc<Loaded>,
    e: &Episode,
    frozen: &Arc<Frozen>,
    pcm: &Arc<[f32]>,
    tie: TieBreak,
) -> Result<EpisodeRun> {
    let s1b = l.fixture.s1b.as_ref().unwrap();
    let calibration = *s1b
        .calibrations
        .first()
        .ok_or("the fixture has no clock calibration")?;
    let policy = s1b.unit_policy;
    let slots = s1b.plans.bindings.len().max(1) as u32;
    let ring = SetRing::new(slots);
    let (capture_tx, capture_rx) = channel::<Block>(CAPTURE_SLOTS);
    let (witness_tx, witness_rx) = channel::<Witness>(slots.next_power_of_two());
    let (worker_trace, worker_trace_rx) = channel::<Trace>(TRACE_SLOTS);
    let (callback_trace, callback_trace_rx) = channel::<Trace>(TRACE_SLOTS);
    let done = Arc::new(AtomicBool::new(false));
    let collected = Arc::new(AtomicBool::new(false));
    let refused = Arc::new(AtomicU64::new(0));
    let (ready_tx, ready_rx) = mpsc::channel::<Ready>();
    let (start_worker, worker_start) = mpsc::channel::<Start>();
    let (start_callback, callback_start) = mpsc::channel::<Start>();

    let collector = {
        let collected = Arc::clone(&collected);
        spawn("s1b-collect", move || {
            let facts = platform::thread_facts();
            let waiter = Waiter::new().map_err(|e| e.to_string())?;
            let (mut a, mut b) = (worker_trace_rx, callback_trace_rx);
            let mut out = Vec::new();
            loop {
                let finished = collected.load(Ordering::Acquire);
                while let Some(t) = a.recv() {
                    out.push(t);
                }
                while let Some(t) = b.recv() {
                    out.push(t);
                }
                if finished {
                    return Ok((facts, out));
                }
                // Producers never wait on this thread: it drains on a timer.
                waiter.wait(Some(platform::now_ns() + 2_000_000));
            }
        })?
    };

    let worker = {
        let (l, frozen, pcm, done, ring) = (
            Arc::clone(l),
            Arc::clone(frozen),
            Arc::clone(pcm),
            Arc::clone(&done),
            Arc::clone(&ring),
        );
        let announce = Announce::new("prepare", ready_tx.clone());
        let refused = Arc::clone(&refused);
        spawn("s1b-prepare", move || {
            let facts = platform::thread_facts();
            let result = (|| {
                // A fresh thread starts its FFT plans cold, as the bootstrap's passes do.
                let (c0, w0) = (meter::thread_cpu_ns(), platform::now_ns());
                let mut rx = P1Rx::new(
                    harness::config(&l.fixture, 0, 0, false, Some(policy)),
                    Digester::new(l.bounded.clone()),
                )
                .map_err(|f| format!("construct: {f:?}"))?;
                let construct = (meter::thread_cpu_ns() - c0, platform::now_ns() - w0);
                let waiter = Waiter::new().map_err(|e| e.to_string())?;
                announce.ready(waiter.waker());
                let start = worker_start.recv().map_err(|_| "never started")?;
                let host = RealHost(waiter);
                let mut io = Io {
                    capture: capture_rx,
                    witness: witness_tx,
                    selector: Some(start.peer),
                    trace: worker_trace,
                    ring,
                    refused,
                };
                let block = |d: &Due, seq: u64, entry: i64, publish: i64| CaptureBlock {
                    callback_entry_ns: MonoNs(entry),
                    delivery_publish_ns: MonoNs(publish),
                    ..harness::block(seq, d.begin, d.frames as usize, d.gap_before, &l)
                };
                let report = Worker {
                    rx: &mut rx,
                    plan: &start.plan,
                    budget: &*frozen,
                    host: &host,
                    io: &mut io,
                    pcm: &pcm,
                    block: &block,
                    tie,
                }
                .run();
                report.map(|r| (construct, r))
            })();
            done.store(true, Ordering::Release);
            result.map(|(c, r)| (facts, c, r))
        })?
    };

    let callback = {
        let (ring, done, refused) = (Arc::clone(&ring), Arc::clone(&done), Arc::clone(&refused));
        let announce = Announce::new("callback", ready_tx);
        spawn("s1b-callback", move || {
            let facts = platform::thread_facts();
            let waiter = Waiter::new().map_err(|e| e.to_string())?;
            announce.ready(waiter.waker());
            let start = callback_start.recv().map_err(|_| "never started")?;
            let (mut capture, mut witness, mut trace) = (capture_tx, witness_rx, callback_trace);
            let sets = Vec::with_capacity(slots as usize);
            let parked = AtomicBool::new(false);
            let report = Callback {
                schedule: &start.plan.blocks,
                waiter: &waiter,
                worker: &start.peer,
                capture: &mut capture,
                witness: &mut witness,
                ring: &ring,
                trace: &mut trace,
                stop: &done,
                refused: &refused,
                parked: &parked,
            }
            .run(sets);
            Ok((facts, report))
        })?
    };

    let setup = gather(&ready_rx, 2);
    let wakers = setup.as_ref().cloned().unwrap_or_default();
    let started = setup.and_then(|wakers| {
        let origin = platform::now_ns() + ORIGIN_LEAD_NS;
        let (capture, output) = pace::activate(&calibration, origin)?;
        let plan = Arc::new(plan::plan(
            l,
            &capture,
            &output,
            e.session_id,
            e.horizon_sample,
        )?);
        if platform::now_ns() >= origin {
            return Err("lowering the plan ran past the host origin".into());
        }
        for (tx, peer) in [(&start_worker, "callback"), (&start_callback, "prepare")] {
            tx.send(Start {
                plan: Arc::clone(&plan),
                peer: wakers[peer].clone(),
            })
            .map_err(|_| "a thread ended before the origin")?;
        }
        Ok((origin, capture, plan))
    });
    drop((start_worker, start_callback));
    let worker = joined(worker, "s1b-prepare");
    done.store(true, Ordering::Release);
    if let Some(w) = wakers.get("callback") {
        w.wake();
    }
    let callback = joined(callback, "s1b-callback");
    collected.store(true, Ordering::Release);
    let collector = joined(collector, "s1b-collect");
    let (origin_ns, capture_map, plan) = started?;
    let (prepare_facts, construct, report) = worker?;
    let (callback_facts, callback) = callback?;
    let (collect_facts, traces) = collector?;
    Ok(EpisodeRun {
        episode: e.clone(),
        origin_ns,
        capture_map,
        plan,
        report,
        callback,
        traces,
        threads: vec![
            ("prepare", prepare_facts),
            ("callback", callback_facts),
            ("collect", collect_facts),
        ],
        construct,
    })
}

/// Each paced verdict against the unpaced shared pass of the same script:
/// pacing changes when a read runs, never what it decides.
pub fn compare(
    l: &Loaded,
    run: &EpisodeRun,
    policy: hfmodem_engine::p1::UnitPolicy,
) -> Result<(usize, Vec<String>)> {
    let reference = harness::session(l, false, false, SEGMENT_CAPACITY, false, Some(policy))?;
    let by_id: BTreeMap<_, _> = reference
        .verdicts
        .iter()
        .map(|v| (v.verdict.id, &v.verdict))
        .collect();
    let mut mismatches = Vec::new();
    for v in &run.report.verdicts {
        match by_id.get(&v.id) {
            None => mismatches.push(format!("{:?}: no unpaced verdict", v.id)),
            Some(r) => {
                if (r.status, r.decision_digest, r.bits_digest)
                    != (v.status, v.decision_digest, v.bits_digest)
                {
                    mismatches.push(format!(
                        "{:?}: paced {:?} {} {}, unpaced {:?} {} {}",
                        v.id,
                        v.status,
                        to_hex(&v.decision_digest),
                        to_hex(&v.bits_digest),
                        r.status,
                        to_hex(&r.decision_digest),
                        to_hex(&r.bits_digest)
                    ));
                }
            }
        }
    }
    Ok((run.report.verdicts.len(), mismatches))
}

fn walk_json(w: &Walk) -> Value {
    json!({"polls": w.polls, "steps": w.steps, "start_ns": w.start_ns,
        "start": w.start.map(remaining_json),
        "overrun_at_resume": w.overrun_at_resume, "overrun_at_finish": w.overrun_at_finish})
}

fn remaining_json(r: bounds::Remaining) -> Value {
    match r {
        bounds::Remaining::Bounded {
            cpu_ns,
            dispatch_ns,
        } => json!({"bounded": {"cpu_ns": cpu_ns, "dispatch_ns": dispatch_ns}}),
        bounds::Remaining::Missing => json!("missing_bound"),
        bounds::Remaining::Overrun => json!("overrun"),
    }
}

fn map_json(m: &SampleMap) -> Value {
    json!({"origin_sample": m.origin_sample, "origin_ns": m.origin_ns.0,
        "rate": [m.rate.num(), m.rate.den()], "valid": [m.valid.begin(), m.valid.end()],
        "uncertainty_ns": m.uncertainty_ns, "calibration_id": m.calibration_id})
}

fn facts_json(f: &ThreadFacts) -> Value {
    json!({"tid": f.tid, "policy": f.policy, "priority": f.priority, "nice": f.nice,
        "requested": "nothing: no real-time class, affinity or page locking"})
}

/// A stream: canonical `{seq, record: {tag: payload}}` lines, seq from zero.
struct Stream {
    bytes: Vec<u8>,
    rows: u64,
}

impl Stream {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            rows: 0,
        }
    }

    fn push(&mut self, tag: &str, payload: Value) -> Result<()> {
        let line = json!({"seq": self.rows, "record": {tag: payload}});
        let text = fixture::canonical(&line).map_err(|e| format!("stream: {e:?}"))?;
        self.bytes.extend_from_slice(text.as_bytes());
        self.bytes.push(b'\n');
        self.rows += 1;
        Ok(())
    }
}

fn handle_json(h: &Handle) -> Value {
    json!({"slot": h.slot, "generation": h.generation})
}

fn streams(runs: &[EpisodeRun]) -> Result<BTreeMap<&'static str, Stream>> {
    let mut s: BTreeMap<&'static str, Stream> = [
        "steps.jsonl",
        "calls.jsonl",
        "ready.jsonl",
        "capture.jsonl",
        "ready_sets.jsonl",
        "rx_timing.jsonl",
        "cold.jsonl",
    ]
    .into_iter()
    .map(|n| (n, Stream::new()))
    .collect();
    for (episode, run) in runs.iter().enumerate() {
        let plan = &run.plan;
        let kind = |j: u32| plan.specs[j as usize].kind;
        s.get_mut("cold.jsonl").unwrap().push(
            "construct",
            json!({"episode": episode, "cpu_ns": run.construct.0, "wall_ns": run.construct.1}),
        )?;
        let mut submitted = std::collections::BTreeSet::new();
        for t in &run.traces {
            match t.tag {
                Tag::Segment => {
                    // A request job's first segment is its submit, a call.
                    let step = matches!(plan.work[t.job as usize], Work::Request { .. })
                        && !submitted.insert(t.job);
                    let name = if step { "steps.jsonl" } else { "calls.jsonl" };
                    s.get_mut(name).unwrap().push(
                        "segment",
                        json!({"episode": episode, "job": t.job, "kind": kind(t.job).name(),
                            "enter_ns": t.a, "return_ns": t.b, "cpu_ns": t.c, "polls": t.d}),
                    )?;
                }
                Tag::Ready => {
                    let spec = &plan.specs[t.job as usize];
                    s.get_mut("ready.jsonl").unwrap().push(
                        "ready",
                        json!({"episode": episode, "job": t.job, "job_kind": spec.kind.name(),
                            "ready_ns": t.a, "dispatch_ns": t.b,
                            "ready_cause": CAUSES[t.c as usize].name(),
                            "dispatcher_cpu_ns": t.d, "deadline_ns": spec.deadline,
                            "predecessor_jobs": spec.deps}),
                    )?;
                }
                Tag::Arrival => s.get_mut("capture.jsonl").unwrap().push(
                    "delivery",
                    json!({"episode": episode, "block_seq": t.job, "due_ns": t.a,
                        "callback_entry_ns": t.b, "publish_ns": t.c as i64, "lost": t.d == 1}),
                )?,
                Tag::Witness => {}
            }
        }
        for (w, at, set) in &run.callback.sets {
            let sets = s.get_mut("ready_sets.jsonl").unwrap();
            if let Some(set) = set {
                let facts: Vec<Value> = set
                    .facts
                    .iter()
                    .map(|f| {
                        json!({"request": [f.request.connect_gen(), f.request.ordinal()],
                            "decision": to_hex(&f.decision),
                            "outputs": [f.outputs.slot, f.outputs.generation],
                            "process_end_ns": f.process_end_ns, "eligible": f.eligible(),
                            "reason": f.reason.name()})
                    })
                    .collect();
                let o = &set.opportunity;
                sets.push(
                    "set",
                    json!({"episode": episode, "handle": handle_json(&w.set), "set": {
                        "opportunity": {"session_id": o.session_id.to_string(),
                            "grid_epoch": o.grid_epoch, "raster_index": o.raster_index,
                            "subslot": o.subslot, "direction": o.direction},
                        "path_id": set.path_id, "through_control_seq": set.through_control_seq,
                        "facts_by_row": facts}}),
                )?;
            }
            sets.push(
                "witness",
                json!({"episode": episode, "witness": {"set": handle_json(&w.set),
                    "publication_seq": w.publication_seq, "published_by": w.published_by},
                    "drained_ns": at, "set_matched": set.is_some()}),
            )?;
        }
        for r in &run.report.reads {
            s.get_mut("rx_timing.jsonl").unwrap().push(
                "read",
                json!({"episode": episode, "job": r.job,
                    "id": [r.id.connect_gen(), r.id.ordinal()], "kind": r.kind.name(),
                    "submitted_ns": r.submitted_ns, "end_ns": r.end_ns,
                    "deadline_ns": plan.specs[r.job].deadline, "walk": walk_json(&r.walk),
                    "aborted": r.aborted.map(|a| format!("{a:?}").to_lowercase()),
                    "unbounded_after_abort": r.colder}),
            )?;
        }
    }
    Ok(s)
}

fn max_json(m: &BTreeMap<&'static str, crate::worker::Max>) -> Value {
    m.iter()
        .map(|(k, v)| {
            (
                k.to_string(),
                json!({"n": v.n, "cpu_max_ns": v.cpu_ns, "wall_max_ns": v.wall_ns,
                    "polls_max": v.polls}),
            )
        })
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// Every episode of the campaign that names this fixture, then the receipt.
pub fn run(o: &Options) -> Result<PathBuf> {
    let caps = provenance::caps()?;
    let threads_start = meter::threads();
    let l = Arc::new(harness::load_paced(&o.fixture, &o.data)?);
    let s1b = l.fixture.s1b.as_ref().unwrap();
    let c: Campaign = campaign::read(
        &fs::read(&o.campaign).map_err(|e| format!("{}: {e}", o.campaign.display()))?,
    )?;
    if c.unit_policy_id != s1b.unit_policy.id {
        return Err(format!(
            "the campaign steps by {}, the fixture by {}",
            c.unit_policy_id, s1b.unit_policy.id
        ));
    }
    let run = if o.diagnostic {
        Run::Diagnostic
    } else {
        Run::Timed
    };
    if !o.diagnostic {
        if !s1b.incomplete.is_empty() {
            return Err(format!(
                "a healthy activation is blocked: {}",
                s1b.incomplete.join(", ")
            ));
        }
        if !s1b.interleavings.is_empty() {
            return Err("a mid-read control has no bootstrap bounds: diagnostic only".into());
        }
        if c.coverage == Coverage::Smoke {
            return Err("a smoke campaign carries no timing evidence: run it diagnostic".into());
        }
    }
    let frozen = Arc::new(bounds::admit(&l, run).map_err(refusal)?);
    let pcm: Arc<[f32]> = harness::samples(&l)?.into();
    let episodes: Vec<&Episode> = c
        .order
        .iter()
        .filter(|e| e.fixture_id == l.fixture.id)
        .collect();
    if episodes.is_empty() {
        return Err("the campaign names no episode of this fixture".into());
    }
    let horizon = l.fixture.manifest.horizon_sample;
    let mut runs = Vec::new();
    let mut results = Vec::new();
    for e in episodes {
        if e.initial_connect_gen != 0 {
            return Err(format!(
                "episode {}: the receiver starts at connect 0, as generated",
                e.ordinal
            ));
        }
        if e.horizon_sample > horizon
            || (c.coverage == Coverage::Full && e.horizon_sample != horizon)
        {
            return Err(format!(
                "episode {}: horizon {}",
                e.ordinal, e.horizon_sample
            ));
        }
        let r = episode(&l, e, &frozen, &pcm, o.tie)?;
        let (compared, mismatches) = if s1b.fault_script.is_none() {
            compare(&l, &r, s1b.unit_policy)?
        } else {
            // A fault case's reads see its gaps and delays; its expected
            // outcomes are the selector's to check (B8).
            (0, Vec::new())
        };
        let overruns: Vec<Value> = r
            .report
            .reads
            .iter()
            .filter(|x| x.walk.overrun_at_resume || x.walk.overrun_at_finish)
            .map(|x| json!([x.id.connect_gen(), x.id.ordinal()]))
            .collect();
        results.push(json!({
            "ordinal": e.ordinal, "session_id": e.session_id.to_string(),
            "origin_ns": r.origin_ns, "capture_map": map_json(&r.capture_map),
            "horizon_sample": e.horizon_sample,
            "threads": r.threads.iter().map(|(n, f)| (n.to_string(), facts_json(f)))
                .collect::<serde_json::Map<_, _>>(),
            "verdicts": r.report.verdicts.len(), "compared": compared,
            "mismatches": mismatches, "overruns": overruns,
            "sets": {"planned": r.plan.sets.len(), "published": r.report.published,
                "drained": r.callback.sets.len(),
                "matched": r.callback.sets.iter().filter(|x| x.2.is_some()).count(),
                "capacity": r.report.capacity},
            "ready_set_walks": r.report.sets.iter()
                .map(|(b, p)| json!({"build": walk_json(b), "publish": walk_json(p)}))
                .collect::<Vec<_>>(),
            "segments": max_json(&r.report.segments), "steps": max_json(&r.report.steps),
            "capture": {"delivered": r.callback.delivered, "refused": r.callback.refused,
                "late_batches": r.callback.late_batches, "most_at_once": r.callback.most_at_once},
            "trace": {"collected": r.traces.len(),
                "dropped": r.report.trace_dropped + r.callback.trace_dropped,
                "dropped_by": {"prepare": r.report.trace_dropped,
                    "callback": r.callback.trace_dropped},
                "witnesses_dropped": r.callback.witnesses_dropped},
        }));
        runs.push(r);
    }
    let failed: Vec<&Value> = results.iter().filter(|r| semantic_failure(r)).collect();
    let semantic = if failed.is_empty() {
        "passed"
    } else {
        "failed"
    };
    let threads_end = meter::threads();
    fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let mut digests = serde_json::Map::new();
    for (name, stream) in streams(&runs)? {
        write(&o.out.join(name), &stream.bytes)?;
        digests.insert(
            name.into(),
            json!({"sha256": to_hex(&sha256(&stream.bytes)), "bytes": stream.bytes.len(),
                "rows": stream.rows}),
        );
    }
    let missing = &frozen.missing;
    let transport = json!({
        "block": transport_cost(Block {seq: 1, entry_ns: 2, publish_ns: 3}),
        "witness": transport_cost(Witness {set: Handle {slot: 1, generation: 2},
            publication_seq: 3, published_by: 4}),
        "trace": transport_cost(Trace {tag: Tag::Segment, job: 1, a: 2, b: 3, c: 4, d: 5}),
        "unit": "thread CPU ns per send and receive, [p99.9, max]",
    });
    let receipt = json!({
        "schema": "hfmodem-s1b-paced-v1",
        "status": "measured",
        "evidence_class": "development",
        "acceptance": "not-an-R16-receipt",
        "scope": "B7: host pacing, channels, the preparation worker and paired meters. \
                  Selection, output and keys (B8), probes and the recording tap (B9), \
                  periods, reserves and verdicts (B10) are not part of it.",
        "build": provenance::build(),
        "build_id": provenance::build_id().as_ref().map(to_hex),
        "platform": provenance::platform(caps, threads_start, threads_end),
        "run": {
            "fixture": to_hex(&l.fixture.id),
            "campaign": to_hex(&c.id),
            "coverage": match c.coverage { Coverage::Smoke => "smoke", Coverage::Full => "full" },
            "diagnostic": o.diagnostic,
            "timing_evidence": !o.diagnostic,
            "accelerated": false,
            "unit_policy": s1b.unit_policy.id,
            "cpu2_tie_break": o.tie.name(),
            "ready_set_k": crate::ready::READY_SET_K.get(),
            "bounds": {"missing": missing, "file": s1b.bounds_file.as_ref().map(|b| &b.0)},
            "block_frames": fixture::s1b::BLOCK_FRAMES,
            "thread_caps": "all six at 1",
            "threads_joined": true,
        },
        "results": {"semantic": semantic, "episodes": results, "transport": transport},
        "gates": {"status": "incomplete",
            "unknown": "period, reserve and gate accounting is B10's; selection, output and key \
                        gates need B8, and the probes B9"},
        "streams": digests,
    });
    let path = o.out.join("receipt.json");
    let text = serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())?;
    write(&path, text.as_bytes())?;
    if !failed.is_empty() {
        return Err(format!("semantic failures; see {}", path.display()));
    }
    Ok(path)
}

/// An episode result the semantic verdict fails: a decision unlike the
/// unpaced pass, any dropped trace or witness from any thread, or Capacity.
pub fn semantic_failure(e: &Value) -> bool {
    e["mismatches"].as_array().is_none_or(|m| !m.is_empty())
        || e["trace"]["dropped"] != 0
        || e["trace"]["witnesses_dropped"] != 0
        || e["capture"]["refused"] != 0
        || e["sets"]["capacity"]
            .as_array()
            .is_none_or(|c| !c.is_empty())
}

fn write(p: &Path, bytes: &[u8]) -> Result<()> {
    fs::write(p, bytes).map_err(|e| format!("{}: {e}", p.display()))
}

/// `hfmodem-s1b bounds`: the bootstrap (S1b design §8).
#[derive(Clone, Debug)]
pub struct BoundsOptions {
    pub fixture: PathBuf,
    pub data: PathBuf,
    pub out: PathBuf,
    pub policy: UnitPolicy,
    pub repeat: u32,
}

/// The decision every trial row requires and every trial read reached.
const TRIAL_DECISION: Digest = Digest([0x5e; 32]);
/// How long a hand-off may wait for the callback before the trial fails.
const HANDOFF_NS: i64 = 5_000_000_000;
/// A callback that has stored `parked` may not yet be in its wait; this
/// long settles it there.
const SETTLE: std::time::Duration = std::time::Duration::from_millis(1);

/// One pass's ready-set trials, built before the pass so that the pass's
/// reads leave them cold (S1b design §8).
pub struct TrialSets {
    plan: Plan,
    facts: BTreeMap<RequestId, ReadFacts>,
    ring: Arc<SetRing>,
}

impl TrialSets {
    /// `sets` full sets over `requests` reads. Every read ended `Complete`
    /// with its row's decision, inside a bounded start and before T, so each
    /// fact runs its whole chain to eligible. The ring has `slots` slots with
    /// all but the last held, so every claim scans them all.
    pub fn new(sets: usize, slots: u32, requests: u32) -> Self {
        let requests = requests.max(1);
        let facts = (0..requests)
            .map(|i| {
                let id = RequestId::new(0, i);
                let read = ReadFacts {
                    id,
                    status: RxStatus::Complete,
                    decision: TRIAL_DECISION,
                    outputs: OutputsRef {
                        slot: 0,
                        generation: 0,
                    },
                    start_ns: 0,
                    end_ns: 0,
                    start: bounds::Remaining::Bounded {
                        cpu_ns: 0,
                        dispatch_ns: 0,
                    },
                    overrun: false,
                    gap: false,
                };
                (id, read)
            })
            .collect();
        let (mut specs, mut work, mut set_plans) = (Vec::new(), Vec::new(), Vec::new());
        for set in 0..sets {
            let opportunity = OpportunityId {
                session_id: 0,
                grid_epoch: 0,
                raster_index: set as i64,
                subslot: 0,
                direction: 0,
            };
            let rows = (0..PLAN_ROWS_MAX)
                .map(|i| PlanRow {
                    plan_id: i as u64,
                    opportunity_id: opportunity,
                    path_id: 0,
                    predicate: 0,
                    required_request: RequestId::new(0, i as u32 % requests),
                    required_decision: TRIAL_DECISION,
                    waveform: WaveformId(Digest([0; 32])),
                    frames: 0,
                    transition_id: 0,
                    credit_delta: 0,
                    next_default: 0,
                })
                .collect();
            let build = specs.len();
            // Each build is released at once, each publication by its build.
            for (kind, release, deps, w) in [
                (
                    Kind::ReadySetBuild,
                    Some(0),
                    Vec::new(),
                    Work::Build { set },
                ),
                (
                    Kind::ReadySetPublish,
                    None,
                    vec![build],
                    Work::Publish { set },
                ),
            ] {
                specs.push(Spec {
                    kind,
                    release,
                    // Sets in order, each built then published.
                    deadline: specs.len() as i64,
                    deps,
                    request: None,
                    arrival: false,
                    early: 0,
                });
                work.push(w);
            }
            set_plans.push(SetPlan {
                opportunity,
                path_id: 0,
                rows,
                t_ns: vec![i64::MAX; PLAN_ROWS_MAX],
                s_ns: None,
                through_control_seq: 0,
                build,
                publish: build + 1,
            });
        }
        let ring = SetRing::new(slots.max(1));
        for _ in 1..ring.slots() {
            ring.claim();
        }
        Self {
            plan: Plan {
                specs,
                work,
                blocks: Vec::new(),
                block_jobs: Vec::new(),
                requests: Vec::new(),
                sets: set_plans,
                interleaves: Vec::new(),
            },
            facts,
            ring,
        }
    }
}

/// What one pass of trials did.
pub struct TrialPass {
    pub report: Report,
    pub callback: CallbackReport,
    /// Publications handed off: each after its slot's acknowledgment and a
    /// parked callback.
    pub handoffs: u64,
    /// Sets each of whose steps ran after a cache sweep.
    pub swept: u64,
    /// Traces the collection thread drained.
    pub traces: u64,
}

/// Touches every cache line of `buf`, outside any meter.
fn sweep_cache(buf: &mut [u8]) {
    for i in (0..buf.len()).step_by(64) {
        buf[i] = buf[i].wrapping_add(1);
    }
    std::hint::black_box(buf);
}

/// Waits, outside the meter, until `ring`'s `slot` is acknowledged and the
/// callback is parked, then lets it settle into its wait.
fn handoff(ring: &SetRing, slot: u32, parked: &AtomicBool) -> Result<()> {
    let deadline = platform::now_ns() + HANDOFF_NS;
    while !(ring.is_free(slot) && parked.load(Ordering::Acquire)) {
        if platform::now_ns() > deadline {
            return Err("the callback never acknowledged and parked".into());
        }
        thread::yield_now();
    }
    thread::sleep(SETTLE);
    Ok(())
}

/// One pass of ready-set trials on this thread through the worker's own
/// loop (S1b design §8). A callback thread drains each witness and
/// acknowledges its slot, and a collection thread drains the traces, as in
/// an episode. The first set and every second after it sweep the cache
/// before each step. Any refused claim, witness or trace fails the pass.
pub fn trial_pass<E: Engine, B: Budget>(
    rx: &mut E,
    budget: &B,
    t: TrialSets,
    sweep: &mut [u8],
) -> Result<TrialPass> {
    let TrialSets { plan, facts, ring } = t;
    let last = ring.slots() - 1;
    let sets = plan.sets.len();
    let (witness_tx, witness_rx) = channel::<Witness>(ring.slots().next_power_of_two());
    let (worker_trace, worker_trace_rx) = channel::<Trace>(TRACE_SLOTS);
    let (callback_trace, callback_trace_rx) = channel::<Trace>(TRACE_SLOTS);
    let (done, collected, parked) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let waiter = Waiter::new().map_err(|e| e.to_string())?;
    let (ready_tx, ready_rx) = mpsc::channel::<Ready>();

    let collector = {
        let collected = Arc::clone(&collected);
        spawn("s1b-collect", move || {
            let waiter = Waiter::new().map_err(|e| e.to_string())?;
            let (mut a, mut b) = (worker_trace_rx, callback_trace_rx);
            let mut n = 0u64;
            loop {
                let finished = collected.load(Ordering::Acquire);
                while a.recv().is_some() {
                    n += 1;
                }
                while b.recv().is_some() {
                    n += 1;
                }
                if finished {
                    return Ok(n);
                }
                waiter.wait(Some(platform::now_ns() + 2_000_000));
            }
        })?
    };
    let callback = {
        let (ring, done, parked) = (Arc::clone(&ring), Arc::clone(&done), Arc::clone(&parked));
        let worker = waiter.waker();
        let announce = Announce::new("callback", ready_tx);
        spawn("s1b-callback", move || {
            let waiter = Waiter::new().map_err(|e| e.to_string())?;
            announce.ready(waiter.waker());
            let (mut capture, _) = channel::<Block>(1);
            let (mut witness, mut trace) = (witness_rx, callback_trace);
            let refused = AtomicU64::new(0);
            Ok(Callback {
                schedule: &[],
                waiter: &waiter,
                worker: &worker,
                capture: &mut capture,
                witness: &mut witness,
                ring: &ring,
                trace: &mut trace,
                stop: &done,
                refused: &refused,
                parked: &parked,
            }
            .run(Vec::with_capacity(sets)))
        })?
    };

    let peer = gather(&ready_rx, 1).map(|mut w| w.remove("callback").unwrap());
    let driven = peer.clone().and_then(|peer| {
        let (_, capture) = channel::<Block>(1);
        let mut io = Io {
            capture,
            witness: witness_tx,
            selector: Some(peer),
            trace: worker_trace,
            ring: Arc::clone(&ring),
            refused: Arc::new(AtomicU64::new(0)),
        };
        let (mut seen, mut handoffs, mut swept, mut fault) = (0, 0, 0, None);
        let mut last_swept = None;
        // The first wake, too, finds the callback waiting.
        handoff(&ring, last, &parked)?;
        let mut between = |j: usize, published: u64| {
            // After a failed hand-off the pass is already lost: finish it
            // without waiting on a callback that will not answer.
            if published > seen && fault.is_none() {
                seen = published;
                handoffs += 1;
                if let Err(e) = handoff(&ring, last, &parked) {
                    fault = Some(e);
                }
            }
            let (Work::Build { set } | Work::Publish { set }) = plan.work[j] else {
                unreachable!("a trial plan holds ready-set jobs only")
            };
            if set % 2 == 0 {
                sweep_cache(sweep);
                if last_swept != Some(set) {
                    swept += 1;
                    last_swept = Some(set);
                }
            }
        };
        let host = RealHost(Waiter::new().map_err(|e| e.to_string())?);
        let block = |_: &Due, _: u64, _: i64, _: i64| -> CaptureBlock {
            unreachable!("a trial ingests nothing")
        };
        let report = Worker {
            rx,
            plan: &plan,
            budget,
            host: &host,
            io: &mut io,
            pcm: &[],
            block: &block,
            tie: TieBreak::Release,
        }
        .trial(facts, &mut between)?;
        match fault {
            Some(e) => Err(e),
            None => Ok((report, handoffs, swept)),
        }
    });
    done.store(true, Ordering::Release);
    if let Ok(p) = &peer {
        p.wake();
    }
    let callback = joined(callback, "s1b-callback");
    collected.store(true, Ordering::Release);
    let traces = joined(collector, "s1b-collect")?;
    let (report, handoffs, swept) = driven?;
    let callback = callback?;
    let refusals: Vec<String> = report
        .capacity
        .iter()
        .cloned()
        .chain((report.trace_dropped > 0).then(|| format!("{} traces", report.trace_dropped)))
        .chain(
            (callback.trace_dropped > 0)
                .then(|| format!("{} callback traces", callback.trace_dropped)),
        )
        .chain(
            (callback.witnesses_dropped > 0)
                .then(|| format!("{} witnesses", callback.witnesses_dropped)),
        )
        .collect();
    if !refusals.is_empty() {
        return Err(format!("a trial was refused: {}", refusals.join(", ")));
    }
    if report.published != sets as u64 {
        return Err(format!(
            "{} of {sets} trial sets published",
            report.published
        ));
    }
    Ok(TrialPass {
        report,
        callback,
        handoffs,
        swept,
        traces,
    })
}

/// Folds a pass into each job's measurement, refusing any job that did not
/// make its structural units in exact k-unit steps.
pub fn absorb(m: &mut [ReadyMeasured; 2], p: &TrialPass) -> Result<()> {
    let jobs = [
        (Kind::ReadySetBuild, BUILD_UNITS_MAX),
        (Kind::ReadySetPublish, PUBLISH_UNITS_MAX),
    ];
    for (i, (kind, units)) in jobs.into_iter().enumerate() {
        let x = &mut m[i];
        for walks in &p.report.sets {
            let w = if i == 0 { walks.0 } else { walks.1 };
            let steps = fixture::s1b::steps(units, READY_SET_K.get());
            if w.polls != units || w.steps != steps {
                return Err(format!(
                    "a full {} made {} units in {} steps, not {units} in {steps}",
                    kind.name(),
                    w.polls,
                    w.steps
                ));
            }
            x.jobs += 1;
            x.units_max = x.units_max.max(w.polls);
        }
        let seg = p
            .report
            .segments
            .get(kind.name())
            .copied()
            .unwrap_or_default();
        x.steps += seg.n;
        x.step_cpu_max_ns = x.step_cpu_max_ns.max(seg.cpu_ns);
        x.step_polls_max = x.step_polls_max.max(seg.polls);
        x.cold += p.swept;
    }
    Ok(())
}

/// The bootstrap (S1b design §8): S1's shared and rebuilt request passes,
/// each followed by one pass of this episode's ready-set trials, then
/// `bootstrap.json` and the `bounds.jsonl` that follows from it in `--out`.
/// The number of bound rows and the input class.
pub fn bootstrap(o: &BoundsOptions) -> Result<(usize, String)> {
    let caps = provenance::caps()?;
    let l = harness::load_script(&o.fixture, &o.data)?;
    let f = &l.fixture;
    let sets = bounds::sets(f);
    let requests = f
        .script
        .iter()
        .filter(|x| matches!(x.op, fixture::Op::Request(_)))
        .count() as u32;
    let slots = f.s1b.as_ref().map_or(0, |s| s.plans.bindings.len()).max(1) as u32;
    let budget = Frozen::placeholder(&bounds::needs(f));
    // Built before any pass: neither its construction nor its sweep buffer's
    // first touch is a trial's.
    let mut rx = P1Rx::new(
        harness::config(f, 0, 0, false, Some(o.policy)),
        Digester::new(l.bounded.clone()),
    )
    .map_err(|e| format!("construct: {e:?}"))?;
    let mut sweep = vec![1u8; platform::sweep_bytes()];
    let mut measured = [ReadyMeasured::default(); 2];
    let mut next = (sets > 0).then(|| TrialSets::new(sets, slots, requests));
    let mut b = Bootstrap::measure(&l, o.policy, o.repeat, caps, &mut || {
        let Some(t) = next.take() else {
            return Ok(());
        };
        let pass = trial_pass(&mut rx, &budget, t, &mut sweep)?;
        absorb(&mut measured, &pass)?;
        next = Some(TrialSets::new(sets, slots, requests));
        Ok(())
    })?;
    if sets > 0 {
        b.ready = Some(measured);
    }
    let receipt = b.receipt();
    let rows = bounds::derive(&receipt)?;
    fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    write(&o.out.join(bounds::RECEIPT_FILE), &receipt)?;
    write(&o.out.join(bounds::BOUNDS_FILE), &bounds::encode(&rows))?;
    Ok((rows.len(), bounds::input_class(f)?))
}
