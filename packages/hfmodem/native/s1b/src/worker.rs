// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The preparation thread (S1b design §3.1–3.2, CPU2): the sole owner of the
//! receiver, dispatching the episode's jobs by actual EDF on host time. Each
//! dispatch runs one segment, one engine call or one k-unit step, metered as
//! a pair of thread CPU and host-time span.
//!
//! Every resume of a bounded job asks `remaining` of the polls it has made,
//! and every finish asks `finished`, so overruns are recorded, never
//! assumed away. A control runs between reads: the state chain makes each
//! wait for the read before it, and a control that finds a read in flight
//! without a negative script's interleaving naming it is a fault. Where an
//! interleaving aborts a read in flight, every later read is unbounded
//! (`Missing`): the bootstrap measured no read after an abort, and an abort
//! changes which FFT plans the next read finds.
use std::collections::BTreeMap;

use hfmodem_engine::{
    boundary::{
        CaptureBlock, Disposition, DispositionKind, PreparedRx, RequestId, RxFault, RxKind,
        RxVerdict, SampleRange, StepOutcome,
    },
    p1::P1Rx,
};
use hfmodem_s1::{
    bounds::{Frozen, Need, Remaining},
    fixture::s1b::JobKind as BoundJob,
    meter,
    model::{JobKind, TieBreak},
};

use crate::{
    channel::{Receiver, Record, Sender, halves, whole},
    edf::{Edf, Kind},
    pace::Due,
    plan::{Plan, Work},
    platform::{self, Waker},
    ready::{self, READY_SET_K, ReadFacts, ReadySet, SetRing, Witness},
    trace::{Tag, Trace},
};

pub type Result<T> = std::result::Result<T, String>;

/// The receiver as the worker drives it.
pub trait Engine: PreparedRx {
    /// Driver polls over the receiver's life.
    fn polls(&self) -> u64;
}

impl Engine for P1Rx {
    fn polls(&self) -> u64 {
        self.counters().polls
    }
}

/// The frozen bounds, as the worker asks of them.
pub trait Budget {
    fn remaining(&self, need: Need, polls_done: u64) -> Remaining;
    fn finished(&self, need: Need, polls: u64) -> Remaining;
    fn cancelled(&self, need: Need) -> Remaining;
}

impl Budget for Frozen {
    fn remaining(&self, need: Need, polls_done: u64) -> Remaining {
        Frozen::remaining(self, need, polls_done)
    }
    fn finished(&self, need: Need, polls: u64) -> Remaining {
        Frozen::finished(self, need, polls)
    }
    fn cancelled(&self, need: Need) -> Remaining {
        Frozen::cancelled(self, need)
    }
}

/// Host time and the wait for it.
pub trait Host {
    fn now(&self) -> i64;
    /// Blocks until `ready()` or the deadline.
    fn wait(&self, deadline_ns: Option<i64>, ready: &mut dyn FnMut() -> bool);
}

/// One capture delivery, callback thread to worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub seq: u64,
    pub entry_ns: i64,
    pub publish_ns: i64,
}

impl Record for Block {
    const WORDS: usize = 6;

    fn encode(&self, out: &mut [u32]) {
        out[0..2].copy_from_slice(&halves(self.seq));
        out[2..4].copy_from_slice(&halves(self.entry_ns as u64));
        out[4..6].copy_from_slice(&halves(self.publish_ns as u64));
    }

    fn decode(w: &[u32]) -> Self {
        Self {
            seq: whole(w[0], w[1]),
            entry_ns: whole(w[2], w[3]) as i64,
            publish_ns: whole(w[4], w[5]) as i64,
        }
    }
}

pub struct Io {
    pub capture: Receiver<Block>,
    pub witness: Sender<Witness>,
    pub selector: Option<Waker>,
    pub trace: Sender<Trace>,
    pub ring: std::sync::Arc<SetRing>,
    /// Blocks the callback could not deliver for a full capture channel.
    pub refused: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

/// One bounded job's walk through its bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Walk {
    pub polls: u64,
    pub steps: u64,
    pub start_ns: Option<i64>,
    pub start: Option<Remaining>,
    /// A resume found the job past its bound.
    pub overrun_at_resume: bool,
    /// The finish found the job past its bound.
    pub overrun_at_finish: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Abort {
    Cancel,
    Reset,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReadReport {
    pub job: usize,
    pub id: RequestId,
    pub kind: RxKind,
    pub walk: Walk,
    pub submitted_ns: Option<i64>,
    pub end_ns: Option<i64>,
    pub aborted: Option<Abort>,
    /// Its bounds were withheld after an earlier mid-read abort.
    pub colder: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Max {
    pub n: u64,
    pub cpu_ns: u64,
    pub wall_ns: u64,
    pub polls: u64,
}

impl Max {
    fn add(&mut self, cpu_ns: u64, wall_ns: u64, polls: u64) {
        self.n += 1;
        self.cpu_ns = self.cpu_ns.max(cpu_ns);
        self.wall_ns = self.wall_ns.max(wall_ns);
        self.polls = self.polls.max(polls);
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub reads: Vec<ReadReport>,
    pub verdicts: Vec<RxVerdict>,
    pub dispositions: Vec<Disposition>,
    /// Ready-set jobs by set: build then publish.
    pub sets: Vec<(Walk, Walk)>,
    pub published: u64,
    /// Sets refused for want of a free ring slot or witness slot.
    pub capacity: Vec<String>,
    /// The episode stopped before every job ran.
    pub ended_early: bool,
    pub segments: BTreeMap<&'static str, Max>,
    pub steps: BTreeMap<&'static str, Max>,
    pub trace_dropped: u64,
}

enum Outcome {
    Yield,
    Park,
    Done,
}

enum Job {
    Idle,
    /// A reset that has reset and has its dispositions to drain.
    Draining,
    Read {
        need: Need,
        submitted: bool,
        aborted: Option<Abort>,
        /// Submitted after a mid-read abort, so no bound applies.
        cold: bool,
    },
    Build(ready::Build),
    Publish(ready::Publish),
}

pub struct Worker<'a, E, B, H> {
    pub rx: &'a mut E,
    pub plan: &'a Plan,
    pub budget: &'a B,
    pub host: &'a H,
    pub io: &'a mut Io,
    pub pcm: &'a [f32],
    /// The capture block the engine ingests for a schedule entry.
    pub block: &'a dyn Fn(&Due, u64, i64, i64) -> CaptureBlock,
    pub tie: TieBreak,
}

fn fault(at: &str, f: RxFault) -> String {
    format!("{at}: engine refused: {f:?}")
}

fn need(kind: Kind, rx: Option<RxKind>) -> Need {
    Need {
        job_kind: match kind {
            Kind::ReadySetBuild => BoundJob::ReadySetBuild,
            Kind::ReadySetPublish => BoundJob::ReadySetPublish,
            Kind::Engine(_) => BoundJob::Request,
        },
        kind: rx,
    }
}

impl<E: Engine, B: Budget, H: Host> Worker<'_, E, B, H> {
    pub fn run(self) -> Result<Report> {
        self.drive(BTreeMap::new(), &mut |_, _| {})
    }

    /// The bootstrap's ready-set trials (S1b design §8), through the loop
    /// `run` dispatches by, so a trial step is metered as a run's is. The
    /// plan holds build and publish jobs only, and `facts` stand in for
    /// their reads. `between(job, publications)` runs before each dispatch,
    /// outside the meter.
    pub fn trial(
        self,
        facts: BTreeMap<RequestId, ReadFacts>,
        between: &mut dyn FnMut(usize, u64),
    ) -> Result<Report> {
        self.drive(facts, between)
    }

    fn drive(
        mut self,
        facts: BTreeMap<RequestId, ReadFacts>,
        between: &mut dyn FnMut(usize, u64),
    ) -> Result<Report> {
        let plan = self.plan;
        let mut edf = crate::edf::Edf::new(plan.specs.clone(), self.tie)
            .map_err(|e| format!("job table: {e:?}"))?;
        let mut state: Vec<Job> = plan
            .work
            .iter()
            .map(|w| match w {
                Work::Request { request } => Job::Read {
                    need: need(
                        Kind::Engine(JobKind::Request),
                        Some(plan.requests[*request].params.kind()),
                    ),
                    submitted: false,
                    aborted: None,
                    cold: false,
                },
                Work::Build { .. } => Job::Build(ready::Build::default()),
                Work::Publish { .. } => Job::Publish(ready::Publish::default()),
                _ => Job::Idle,
            })
            .collect();
        let mut r = Run {
            report: Report::default(),
            walks: vec![Walk::default(); plan.work.len()],
            facts,
            arrivals: vec![None; plan.blocks.len()],
            arrived: 0,
            delivered: 0,
            active: None,
            colder: false,
            connect_gen: 0,
            fired: vec![false; plan.interleaves.len()],
            destroyed: BTreeMap::new(),
            built: vec![None; plan.sets.len()],
            publications: 0,
            refused: Vec::new(),
        };
        let mut last_cpu = meter::thread_cpu_ns();
        while !edf.all_done() {
            while let Some(b) = self.io.capture.recv() {
                let i = b.seq as usize;
                if r.arrivals[i].replace(b).is_none() {
                    r.arrived += 1;
                }
                edf.arrived(plan.block_jobs[i], b.publish_ns);
            }
            // A refused block never arrives, so nothing behind it can run:
            // the episode ends here and reports Capacity (§3.1).
            let refused = self.io.refused.load(std::sync::atomic::Ordering::Acquire);
            if refused > 0 {
                r.report.capacity.push(format!(
                    "capture channel refused {refused} block(s); the episode ended there"
                ));
                r.report.ended_early = true;
                break;
            }
            let now = self.host.now();
            let Some(d) = edf.pop(now) else {
                let next = edf.next_release();
                if next.is_none() && r.arrived == plan.blocks.len() {
                    let waiting: Vec<usize> = (0..edf.len())
                        .filter(|&j| edf.state(j) != crate::edf::State::Done)
                        .collect();
                    return Err(format!("no job can run; waiting: {waiting:?}"));
                }
                let (capture, refused) = (&self.io.capture, &self.io.refused);
                self.host.wait(next, &mut || {
                    !capture.is_empty() || refused.load(std::sync::atomic::Ordering::Acquire) > 0
                });
                continue;
            };
            let j = d.job;
            between(j, r.publications);
            let enter = self.host.now();
            let c0 = meter::thread_cpu_ns();
            self.trace(Trace {
                tag: Tag::Ready,
                job: j as u32,
                a: d.ready_since,
                b: enter,
                c: d.cause as u64,
                d: c0 - last_cpu,
            });
            let (p0, u0) = (self.rx.polls(), r.walks[j].polls);
            let outcome = self.segment(&mut r, &mut state, &mut edf, j, enter)?;
            let c1 = meter::thread_cpu_ns();
            let ret = self.host.now();
            // A ready-set step's units are its polls; an engine call's are the driver's.
            let polls = match edf.spec(j).kind {
                Kind::Engine(_) => self.rx.polls() - p0,
                _ => r.walks[j].polls - u0,
            };
            let (cpu, wall) = (c1 - c0, (ret - enter).max(0) as u64);
            self.trace(Trace {
                tag: Tag::Segment,
                job: j as u32,
                a: enter,
                b: ret,
                c: cpu,
                d: polls,
            });
            let spec = edf.spec(j);
            r.report
                .segments
                .entry(spec.kind.name())
                .or_default()
                .add(cpu, wall, polls);
            if let (Job::Read { need, .. }, Work::Request { .. }) = (&state[j], &plan.work[j])
                && r.walks[j].steps > 0
            {
                r.report
                    .steps
                    .entry(need.kind.unwrap().name())
                    .or_default()
                    .add(cpu, wall, polls);
            }
            match outcome {
                Outcome::Yield => edf.yielded(j, ret),
                Outcome::Park => edf.park(j),
                Outcome::Done => edf.complete(j, ret),
            }
            .map_err(|e| format!("job {j}: {e:?}"))?;
            last_cpu = meter::thread_cpu_ns();
        }
        if let Some(i) = r
            .fired
            .iter()
            .position(|f| !f)
            .filter(|_| !r.report.ended_early)
        {
            return Err(format!(
                "interleaving {i}: its read ended before unit {}",
                plan.interleaves[i].after_unit
            ));
        }
        for set in &plan.sets {
            r.report
                .sets
                .push((r.walks[set.build], r.walks[set.publish]));
        }
        r.report.published = r.publications;
        for (s, what) in &r.refused {
            r.report
                .capacity
                .push(format!("set {s}: no free {} slot", what.name()));
        }
        r.report.trace_dropped = self.io.trace.refused();
        Ok(r.report)
    }

    /// A full trace channel counts the drop, which fails the evidence.
    fn trace(&mut self, t: Trace) {
        let _ = self.io.trace.send(&t);
    }

    fn segment(
        &mut self,
        r: &mut Run,
        state: &mut [Job],
        edf: &mut Edf,
        j: usize,
        now: i64,
    ) -> Result<Outcome> {
        let plan = self.plan;
        let at = |what: &str| format!("job {j} ({what})");
        match &plan.work[j] {
            Work::Ingest { block } => {
                let due = &plan.blocks[*block];
                if due.lost {
                    return Ok(Outcome::Done);
                }
                let arrival = r.arrivals[*block].expect("an ingest runs after its arrival");
                let b = (self.block)(due, r.delivered, arrival.entry_ns, arrival.publish_ns);
                r.delivered += 1;
                let begin = due.begin as usize;
                let pcm = &self.pcm[begin..begin + due.frames as usize];
                self.rx
                    .ingest(&b, pcm)
                    .map_err(|f| fault(&at("ingest"), f))?;
                Ok(Outcome::Done)
            }
            Work::Request { request } => {
                let Job::Read {
                    need,
                    submitted,
                    aborted,
                    cold,
                } = &mut state[j]
                else {
                    unreachable!()
                };
                let req = &plan.requests[*request];
                if !*submitted {
                    self.rx.submit(req).map_err(|f| fault(&at("submit"), f))?;
                    *submitted = true;
                    *cold = r.colder;
                    r.report.reads.push(ReadReport {
                        job: j,
                        id: req.id,
                        kind: req.params.kind(),
                        walk: Walk::default(),
                        submitted_ns: Some(now),
                        end_ns: None,
                        aborted: None,
                        colder: r.colder,
                    });
                    return Ok(Outcome::Yield);
                }
                let (need, cold) = (*need, *cold);
                let walk = &mut r.walks[j];
                // The step after an abort polls nothing and only delivers.
                let remaining = match *aborted {
                    Some(_) => self.budget.cancelled(need),
                    None if cold => Remaining::Missing,
                    None => self.budget.remaining(need, walk.polls),
                };
                if walk.steps == 0 {
                    walk.start_ns = Some(now);
                    walk.start = Some(remaining);
                    r.active = Some(j);
                }
                walk.overrun_at_resume |= remaining == Remaining::Overrun;
                walk.steps += 1;
                let p0 = self.rx.polls();
                let outcome = self.rx.step().map_err(|f| fault(&at("step"), f))?;
                walk.polls += self.rx.polls() - p0;
                match outcome {
                    StepOutcome::Verdict(v) => {
                        let finished = if cold {
                            Remaining::Missing
                        } else {
                            self.budget.finished(need, v.counters.polls)
                        };
                        walk.overrun_at_finish = finished == Remaining::Overrun;
                        r.active = None;
                        let end = self.host.now();
                        let support = req.support;
                        let gap = plan.blocks.iter().any(|d| {
                            d.lost
                                && SampleRange::new(d.begin, d.begin + i64::from(d.frames))
                                    .is_ok_and(|b| b.intersects(&support))
                        });
                        r.facts.insert(
                            req.id,
                            ReadFacts {
                                id: v.id,
                                status: v.status,
                                decision: v.decision_digest,
                                outputs: v.outputs,
                                start_ns: walk.start_ns.unwrap(),
                                end_ns: end,
                                start: walk.start.unwrap(),
                                overrun: walk.overrun_at_resume || walk.overrun_at_finish,
                                gap,
                            },
                        );
                        let report = r.report.reads.iter_mut().rev().find(|x| x.job == j);
                        if let Some(x) = report {
                            x.walk = *walk;
                            x.end_ns = Some(end);
                            x.aborted = *aborted;
                        }
                        r.report.verdicts.push(v);
                        Ok(Outcome::Done)
                    }
                    StepOutcome::Yielded => {
                        let polls = walk.polls;
                        let fire =
                            plan.interleaves.iter().enumerate().find(|(i, x)| {
                                x.read == j && !r.fired[*i] && polls >= x.after_unit
                            });
                        if let Some((i, x)) = fire {
                            if polls != x.after_unit {
                                return Err(format!(
                                    "interleaving {i}: unit {} is not a returned k-group boundary",
                                    x.after_unit
                                ));
                            }
                            r.fired[i] = true;
                            edf.met(x.control, self.host.now());
                            return Ok(Outcome::Park);
                        }
                        Ok(Outcome::Yield)
                    }
                    other => Err(format!("{}: the head read {other:?}", at("step"))),
                }
            }
            Work::Release { read } => {
                // A read a reset destroyed has no outputs to release.
                if let Some(f) = r.facts.get(&self.read_id(*read)) {
                    self.rx.release(f.outputs);
                }
                Ok(Outcome::Done)
            }
            Work::Commit(id) | Work::Cancel(id) => {
                let interleaved = self.interleaved(j, r.active);
                if r.active.is_some() && interleaved.is_none() {
                    return Err(format!("{}: a control landed mid-read", at("control")));
                }
                let d = match &plan.work[j] {
                    Work::Commit(_) => self.rx.commit(*id).map_err(|f| fault(&at("commit"), f)),
                    _ => self.rx.cancel(*id).map_err(|f| fault(&at("cancel"), f)),
                }?;
                if let Some(read) = interleaved {
                    if let Job::Read { aborted, .. } = &mut state[read] {
                        *aborted = Some(Abort::Cancel);
                    }
                    r.colder = true;
                    edf.resume(read, self.host.now())
                        .map_err(|e| format!("job {read}: {e:?}"))?;
                }
                r.report.dispositions.push(d);
                Ok(Outcome::Done)
            }
            Work::Clear => {
                if r.active.is_some() {
                    return Err(format!("{}: a control landed mid-read", at("clear")));
                }
                self.rx
                    .clear_memory()
                    .map_err(|f| fault(&at("clear_memory"), f))?;
                Ok(Outcome::Done)
            }
            Work::Reset { connect_gen, start } => {
                if let Job::Idle = state[j] {
                    let interleaved = self.interleaved(j, r.active);
                    if r.active.is_some() && interleaved.is_none() {
                        return Err(format!("{}: a reset landed mid-read", at("reset")));
                    }
                    self.rx
                        .reset(*connect_gen, *start)
                        .map_err(|f| fault(&at("reset"), f))?;
                    r.connect_gen = *connect_gen;
                    if let Some(read) = interleaved {
                        if let Job::Read { aborted, .. } = &mut state[read] {
                            *aborted = Some(Abort::Reset);
                        }
                        if let Some(x) = r.report.reads.iter_mut().rev().find(|x| x.job == read) {
                            x.walk = r.walks[read];
                            x.aborted = Some(Abort::Reset);
                        }
                        r.active = None;
                        r.colder = true;
                        r.destroyed.insert(self.read_id(read), self.host.now());
                        edf.complete(read, self.host.now())
                            .map_err(|e| format!("job {read}: {e:?}"))?;
                    }
                    state[j] = Job::Draining;
                    return Ok(Outcome::Yield);
                }
                let mut out = [Disposition {
                    seq: 0,
                    id: RequestId::new(0, 0),
                    kind: DispositionKind::Cancelled,
                }; 64];
                // Those beyond `out` stay queued until the next drain.
                loop {
                    let n = self.rx.drain_dispositions(&mut out);
                    r.report.dispositions.extend_from_slice(&out[..n]);
                    if n < out.len() {
                        break;
                    }
                }
                Ok(Outcome::Done)
            }
            Work::Finish { final_sample } => {
                self.rx
                    .finish(*final_sample)
                    .map_err(|f| fault(&at("finish"), f))?;
                Ok(Outcome::Done)
            }
            Work::Build { set } => self.build(r, state, j, *set, now),
            Work::Publish { set } => self.publish(r, state, j, *set, now),
        }
    }

    fn read_id(&self, read: usize) -> RequestId {
        match &self.plan.work[read] {
            Work::Request { request } => self.plan.requests[*request].id,
            _ => unreachable!("a release names a request job"),
        }
    }

    /// The parked read an interleaving lets control `j` act on mid-read.
    fn interleaved(&self, j: usize, active: Option<usize>) -> Option<usize> {
        let read = active?;
        self.plan
            .interleaves
            .iter()
            .find(|x| x.control == j && x.read == read)
            .map(|x| x.read)
    }

    fn build(
        &self,
        r: &mut Run,
        state: &mut [Job],
        j: usize,
        s: usize,
        now: i64,
    ) -> Result<Outcome> {
        let set = &self.plan.sets[s];
        let Job::Build(b) = &mut state[j] else {
            unreachable!()
        };
        let reads = ready::Reads {
            facts: &r.facts,
            destroyed: &r.destroyed,
            connect_gen: r.connect_gen,
        };
        let built = &mut r.built[s];
        let mut missing = None;
        let outcome = bounded(
            self.budget,
            &mut r.walks[j],
            Kind::ReadySetBuild,
            now,
            || match b.unit(set, &reads, built) {
                Ok(ended) => ended,
                Err(id) => {
                    missing = Some(id);
                    true
                }
            },
        );
        if let Some(id) = missing {
            return Err(format!("set {s}: no verdict of {id:?} before its build"));
        }
        Ok(outcome)
    }

    fn publish(
        &mut self,
        r: &mut Run,
        state: &mut [Job],
        j: usize,
        s: usize,
        now: i64,
    ) -> Result<Outcome> {
        let Job::Publish(p) = &mut state[j] else {
            unreachable!()
        };
        let set = r.built[s]
            .as_ref()
            .expect("a publication follows its build");
        let io = &mut *self.io;
        let mut signal = ready::Signal {
            ring: &io.ring,
            witness: &mut io.witness,
            selector: io.selector.as_ref(),
            publications: &mut r.publications,
        };
        let mut refused = None;
        let outcome = bounded(
            self.budget,
            &mut r.walks[j],
            Kind::ReadySetPublish,
            now,
            || p.unit(set, &mut signal, &mut refused),
        );
        if let Some(what) = refused {
            r.refused.push((s, what));
        }
        Ok(outcome)
    }
}

/// One ready-set step, its bound asked first and its finish checked, as a
/// read's are.
fn bounded(
    budget: &impl Budget,
    walk: &mut Walk,
    kind: Kind,
    now: i64,
    unit: impl FnMut() -> bool,
) -> Outcome {
    let need = need(kind, None);
    let remaining = budget.remaining(need, walk.polls);
    if walk.steps == 0 {
        walk.start_ns = Some(now);
        walk.start = Some(remaining);
    }
    walk.overrun_at_resume |= remaining == Remaining::Overrun;
    walk.steps += 1;
    let (units, ended) = ready::step(READY_SET_K, unit);
    walk.polls += u64::from(units);
    if !ended {
        return Outcome::Yield;
    }
    walk.overrun_at_finish = budget.finished(need, walk.polls) == Remaining::Overrun;
    Outcome::Done
}

struct Run {
    report: Report,
    walks: Vec<Walk>,
    facts: BTreeMap<RequestId, ReadFacts>,
    arrivals: Vec<Option<Block>>,
    arrived: usize,
    delivered: u64,
    active: Option<usize>,
    colder: bool,
    connect_gen: u32,
    fired: Vec<bool>,
    /// Reads a reset destroyed mid-read, and when.
    destroyed: BTreeMap<RequestId, i64>,
    built: Vec<Option<ReadySet>>,
    publications: u64,
    /// Publications refused a slot, by set: formatted after the run, so no
    /// step formats.
    refused: Vec<(usize, ready::Refused)>,
}

/// The real host: platform time, and the arm, recheck, wait protocol.
pub struct RealHost(pub platform::Waiter);

impl Host for RealHost {
    fn now(&self) -> i64 {
        platform::now_ns()
    }
    fn wait(&self, deadline_ns: Option<i64>, ready: &mut dyn FnMut() -> bool) {
        crate::pace::wait_for(&self.0, deadline_ns, platform::now_ns, ready);
    }
}
