// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The preparation worker on a virtual clock and a scripted receiver (S1b
//! design §3.2): every resume asks its bound and every finish checks it, a
//! read cancelled in flight delivers on one zero-poll step under its own
//! rule, a control never lands mid-read unless a negative script says so,
//! and after such an abort later reads earn no bound. Ready sets step k units
//! at a time and touch no FFT.
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
};

use arrayvec::ArrayVec;
use hfmodem_engine::{boundary::*, receive::spectral::FftCache};
use hfmodem_s1::{
    bounds::{Frozen, Need, ReadyMeasured, Remaining},
    fixture::s1b::JobKind as BoundJob,
    model::{JobKind, TieBreak},
};
use hfmodem_s1b::{
    channel::{Receiver, channel},
    edf::{Kind, Spec},
    pace::Due,
    plan::{Interleave, Plan, SetPlan, Work},
    platform,
    ready::{Reason, SetRing, Witness},
    runner,
    trace::{Tag, Trace},
    worker::{Abort, Budget, Engine, Host, Io, Report, Worker},
};

const K: u32 = 25;

/// A receiver whose reads each make a scripted number of polls, k a step.
struct Scripted {
    total: BTreeMap<RequestId, u64>,
    queue: VecDeque<RequestId>,
    active: Option<(RequestId, u64)>,
    cancelled: Option<(RequestId, u64)>,
    polls: u64,
    seq: u64,
    /// Dispositions a reset leaves to drain.
    queued: VecDeque<Disposition>,
}

impl Scripted {
    fn new(reads: &[(RequestId, u64)]) -> Self {
        Self {
            total: reads.iter().copied().collect(),
            queue: VecDeque::new(),
            active: None,
            cancelled: None,
            polls: 0,
            seq: 0,
            queued: VecDeque::new(),
        }
    }

    fn verdict(&mut self, id: RequestId, status: RxStatus, polls: u64) -> StepOutcome {
        self.seq += 1;
        StepOutcome::Verdict(RxVerdict {
            seq: self.seq,
            id,
            status,
            support: SampleRange::new(0, 1).unwrap(),
            support_epochs: Epochs::default(),
            selected: ArrayVec::new(),
            trials: TrialSummary {
                count: 0,
                digest: Digest([0; 32]),
            },
            outputs: OutputsRef {
                slot: id.ordinal(),
                generation: 1,
            },
            decision_digest: Digest([1; 32]),
            bits_digest: Digest([2; 32]),
            counters: WorkCounters {
                polls,
                ..WorkCounters::default()
            },
        })
    }

    fn disposition(&mut self, id: RequestId, kind: DispositionKind) -> Disposition {
        self.seq += 1;
        Disposition {
            seq: self.seq,
            id,
            kind,
        }
    }
}

impl PreparedRx for Scripted {
    fn ingest(&mut self, _: &CaptureBlock, _: &[f32]) -> Result<IngestReceipt, RxFault> {
        unreachable!("no capture in these scripts")
    }
    fn submit(&mut self, req: &RxRequest) -> Result<(), RxFault> {
        self.queue.push_back(req.id);
        Ok(())
    }
    fn step(&mut self) -> Result<StepOutcome, RxFault> {
        if let Some((id, polls)) = self.cancelled.take() {
            self.active = None;
            return Ok(self.verdict(id, RxStatus::Cancelled, polls));
        }
        if self.active.is_none() {
            match self.queue.pop_front() {
                Some(id) => self.active = Some((id, 0)),
                None => return Ok(StepOutcome::Idle),
            }
        }
        let (id, mut done) = self.active.unwrap();
        for _ in 0..K {
            self.polls += 1;
            done += 1;
            if done == self.total[&id] {
                self.active = None;
                return Ok(self.verdict(id, RxStatus::Complete, done));
            }
        }
        self.active = Some((id, done));
        Ok(StepOutcome::Yielded)
    }
    fn commit(&mut self, id: RequestId) -> Result<Disposition, RxFault> {
        Ok(self.disposition(id, DispositionKind::Committed))
    }
    fn cancel(&mut self, id: RequestId) -> Result<Disposition, RxFault> {
        if let Some((a, done)) = self.active.filter(|(a, _)| *a == id) {
            // The abort is one more driver poll, charged to the cancel.
            self.polls += 1;
            self.cancelled = Some((a, done + 1));
        }
        Ok(self.disposition(id, DispositionKind::Cancelled))
    }
    fn clear_memory(&mut self) -> Result<(), RxFault> {
        Ok(())
    }
    fn reset(&mut self, _: u32, _: i64) -> Result<(), RxFault> {
        self.active = None;
        self.queue.clear();
        Ok(())
    }
    fn finish(&mut self, _: i64) -> Result<(), RxFault> {
        Ok(())
    }
    fn drain_dispositions(&mut self, out: &mut [Disposition]) -> usize {
        let n = out.len().min(self.queued.len());
        for d in &mut out[..n] {
            *d = self.queued.pop_front().unwrap();
        }
        n
    }
    fn outputs(&self, _: OutputsRef) -> Option<&RxOutputs> {
        None
    }
    fn release(&mut self, _: OutputsRef) {}
}

impl Engine for Scripted {
    fn polls(&self) -> u64 {
        self.polls
    }
}

/// Bounds of `units` polls at k = 25 for every read kind, logging each ask.
struct Logged {
    units: u64,
    log: RefCell<Vec<String>>,
}

impl Logged {
    fn new(units: u64) -> Self {
        Self {
            units,
            log: RefCell::new(Vec::new()),
        }
    }

    fn requests(&self) -> Vec<String> {
        self.log
            .borrow()
            .iter()
            .filter(|l| l.starts_with("request"))
            .cloned()
            .collect()
    }

    fn one(n: u64) -> Remaining {
        Remaining::Bounded {
            cpu_ns: n * 100,
            dispatch_ns: n * 10,
        }
    }
}

fn job(need: Need) -> &'static str {
    match need.kind {
        Some(_) => "request",
        None => "ready_set",
    }
}

impl Budget for Logged {
    fn remaining(&self, need: Need, polls_done: u64) -> Remaining {
        self.log
            .borrow_mut()
            .push(format!("{} remaining {polls_done}", job(need)));
        if polls_done >= self.units {
            return Remaining::Overrun;
        }
        Self::one((self.units - polls_done).div_ceil(u64::from(K)))
    }
    fn finished(&self, need: Need, polls: u64) -> Remaining {
        self.log
            .borrow_mut()
            .push(format!("{} finished {polls}", job(need)));
        if polls > self.units {
            Remaining::Overrun
        } else {
            Self::one(0)
        }
    }
    fn cancelled(&self, need: Need) -> Remaining {
        self.log
            .borrow_mut()
            .push(format!("{} cancelled", job(need)));
        Self::one(1)
    }
}

/// Host time that moves a nanosecond each time it is read, and jumps to a
/// deadline when waited on.
struct Virtual(Cell<i64>);

impl Host for Virtual {
    fn now(&self) -> i64 {
        let t = self.0.get();
        self.0.set(t + 1);
        t
    }
    fn wait(&self, deadline_ns: Option<i64>, ready: &mut dyn FnMut() -> bool) {
        if !ready() {
            let d = deadline_ns.expect("a wait with nothing to wake it");
            self.0.set(self.0.get().max(d));
        }
    }
}

fn request(ordinal: u32) -> RxRequest {
    RxRequest {
        id: RequestId::new(0, ordinal),
        support: SampleRange::new(0, 4800).unwrap(),
        valid: SampleRange::new(0, 4800).unwrap(),
        release_sample: 0,
        cutoff_sample: 4800,
        common: Common {
            duration_s: 0.1,
            acquire_hop_s: 0.0,
            acquire_span_s: 0.0,
            frequencies: [Rational::integer(1400), Rational::integer(1600)],
        },
        params: RxParams::Control { at_s: 0.0 },
    }
}

fn spec(kind: Kind, release: Option<i64>, deadline: i64, deps: Vec<usize>) -> Spec {
    Spec {
        kind,
        release,
        deadline,
        deps,
        request: None,
        arrival: false,
        early: 0,
    }
}

const READ: Kind = Kind::Engine(JobKind::Request);
const STATE: Kind = Kind::Engine(JobKind::State);

struct Episode {
    plan: Plan,
    rx: Scripted,
}

fn episode(reads: &[(u32, u64)], jobs: Vec<(Spec, Work)>) -> Episode {
    let (specs, work) = jobs.into_iter().unzip();
    Episode {
        plan: Plan {
            specs,
            work,
            blocks: Vec::new(),
            block_jobs: Vec::new(),
            requests: reads.iter().map(|&(o, _)| request(o)).collect(),
            sets: Vec::new(),
            interleaves: Vec::new(),
        },
        rx: Scripted::new(
            &reads
                .iter()
                .map(|&(o, n)| (RequestId::new(0, o), n))
                .collect::<Vec<_>>(),
        ),
    }
}

struct Ran {
    report: Result<Report, String>,
    traces: Vec<Trace>,
    witnesses: Vec<Witness>,
    ring: std::sync::Arc<SetRing>,
}

fn run(e: &mut Episode, budget: &Logged) -> Ran {
    run_refused(e, budget, 0)
}

/// As `run`, with `refused` capture blocks the callback already could not deliver.
fn run_refused(e: &mut Episode, budget: &Logged, refused: u64) -> Ran {
    let (_capture_tx, capture) = channel(4);
    let (witness, mut witness_rx): (_, Receiver<Witness>) = channel(4);
    let (trace, mut trace_rx) = channel(1 << 12);
    let ring = SetRing::new(4);
    let mut io = Io {
        capture,
        witness,
        selector: None,
        trace,
        ring: std::sync::Arc::clone(&ring),
        refused: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(refused)),
    };
    let host = Virtual(Cell::new(0));
    let block = |_: &Due, _: u64, _: i64, _: i64| -> CaptureBlock { unreachable!() };
    let report = Worker {
        rx: &mut e.rx,
        plan: &e.plan,
        budget,
        host: &host,
        io: &mut io,
        pcm: &[],
        block: &block,
        tie: TieBreak::Release,
    }
    .run();
    let mut traces = Vec::new();
    while let Some(t) = trace_rx.recv() {
        traces.push(t);
    }
    let mut witnesses = Vec::new();
    while let Some(w) = witness_rx.recv() {
        witnesses.push(w);
    }
    Ran {
        report,
        traces,
        witnesses,
        ring,
    }
}

#[test]
fn every_resume_asks_its_bound_and_the_finish_checks_it() {
    // A 60-poll read against a 40-poll bound: steps at 0, 25 and 50 polls.
    let mut e = episode(
        &[(0, 60)],
        vec![(
            spec(READ, Some(0), 100, vec![]),
            Work::Request { request: 0 },
        )],
    );
    let budget = Logged::new(40);
    let report = run(&mut e, &budget).report.unwrap();
    assert_eq!(
        budget.requests(),
        [
            "request remaining 0",
            "request remaining 25",
            "request remaining 50",
            "request finished 60"
        ]
    );
    let w = report.reads[0].walk;
    assert_eq!((w.steps, w.polls), (3, 60));
    assert_eq!(w.start, Some(Logged::one(2)));
    assert!(w.overrun_at_resume && w.overrun_at_finish);
}

#[test]
fn a_read_within_its_bound_records_no_overrun() {
    let mut e = episode(
        &[(0, 40)],
        vec![(
            spec(READ, Some(0), 100, vec![]),
            Work::Request { request: 0 },
        )],
    );
    let budget = Logged::new(40);
    let w = run(&mut e, &budget).report.unwrap().reads[0].walk;
    assert!(!w.overrun_at_resume && !w.overrun_at_finish);
}

/// Bound jk + 1 = 26 at k = 25: the abort leaves the read at 26 polls, where
/// `remaining` would read the delivering step as an overrun.
#[test]
fn a_read_cancelled_in_flight_delivers_on_one_step_bounded_as_cancelled() {
    let mut cancel = spec(STATE, Some(0), 1, vec![]);
    cancel.early = 1;
    let mut e = episode(
        &[(0, 60), (1, 10)],
        vec![
            (
                spec(READ, Some(0), 100, vec![]),
                Work::Request { request: 0 },
            ),
            (cancel, Work::Cancel(RequestId::new(0, 0))),
            (
                spec(READ, Some(0), 200, vec![0, 1]),
                Work::Request { request: 1 },
            ),
        ],
    );
    e.plan.interleaves.push(Interleave {
        read: 0,
        after_unit: 25,
        control: 1,
        reset: false,
    });
    let budget = Logged::new(26);
    let report = run(&mut e, &budget).report.unwrap();
    assert_eq!(
        budget.requests(),
        [
            "request remaining 0",
            "request cancelled",
            "request finished 26"
        ]
    );
    let (a, b) = (&report.reads[0], &report.reads[1]);
    assert_eq!(a.aborted, Some(Abort::Cancel));
    assert_eq!((a.walk.steps, a.walk.polls), (2, 25));
    assert!(!a.walk.overrun_at_resume && !a.walk.overrun_at_finish);
    assert_eq!(report.verdicts[0].status, RxStatus::Cancelled);
    // Every read after the abort runs unbounded: it earns no credit.
    assert!(b.colder);
    assert_eq!(b.walk.start, Some(Remaining::Missing));
}

#[test]
fn a_reset_mid_read_destroys_it_and_later_reads_earn_no_bound() {
    let mut reset = spec(Kind::Engine(JobKind::Reset), Some(0), 1, vec![]);
    reset.early = 1;
    let mut e = episode(
        &[(0, 60), (1, 10)],
        vec![
            (
                spec(READ, Some(0), 100, vec![]),
                Work::Request { request: 0 },
            ),
            (
                reset,
                Work::Reset {
                    connect_gen: 2,
                    start: 0,
                },
            ),
            (
                spec(READ, Some(0), 200, vec![0, 1]),
                Work::Request { request: 1 },
            ),
        ],
    );
    e.plan.interleaves.push(Interleave {
        read: 0,
        after_unit: 25,
        control: 1,
        reset: true,
    });
    let budget = Logged::new(40);
    let report = run(&mut e, &budget).report.unwrap();
    assert_eq!(report.reads[0].aborted, Some(Abort::Reset));
    assert_eq!(report.reads[0].end_ns, None);
    assert_eq!(report.verdicts.len(), 1);
    assert!(report.reads[1].colder);
    assert_eq!(budget.requests(), ["request remaining 0"]);
}

#[test]
fn a_control_that_finds_a_read_in_flight_unbidden_is_a_fault() {
    let mut e = episode(
        &[(0, 60)],
        vec![
            (
                spec(READ, Some(0), 100, vec![]),
                Work::Request { request: 0 },
            ),
            // Released after the read's first step (the virtual clock reads
            // 0 and 1 for the submit, 3 to 5 for that step), due first and
            // chained to nothing: a broken plan.
            (spec(STATE, Some(5), 1, vec![]), Work::Clear),
        ],
    );
    let err = run(&mut e, &Logged::new(100)).report.unwrap_err();
    assert!(err.contains("a control landed mid-read"), "{err}");
}

fn row(plan_id: u64) -> PlanRow {
    PlanRow {
        plan_id,
        opportunity_id: OpportunityId {
            session_id: 3,
            grid_epoch: 0,
            raster_index: 2,
            subslot: 0,
            direction: 0,
        },
        path_id: 0,
        predicate: 0,
        required_request: RequestId::new(0, 0),
        required_decision: Digest([1; 32]),
        waveform: WaveformId(Digest([0; 32])),
        frames: 0,
        transition_id: 0,
        credit_delta: 0,
        next_default: 0,
    }
}

fn set_episode(rows: usize) -> Episode {
    let mut e = episode(
        &[(0, 10)],
        vec![
            (
                spec(READ, Some(0), 100, vec![]),
                Work::Request { request: 0 },
            ),
            (
                spec(Kind::ReadySetBuild, None, 100, vec![0]),
                Work::Build { set: 0 },
            ),
            (
                spec(Kind::ReadySetPublish, None, 100, vec![1]),
                Work::Publish { set: 0 },
            ),
        ],
    );
    e.plan.sets.push(SetPlan {
        opportunity: row(0).opportunity_id,
        path_id: 0,
        rows: (0..rows as u64).map(row).collect(),
        t_ns: vec![1_000_000; rows],
        s_ns: Some(1_000_000),
        through_control_seq: 0,
        build: 1,
        publish: 2,
    });
    e
}

fn unit_polls(traces: &[Trace], job: u32) -> Vec<u64> {
    traces
        .iter()
        .filter(|t| t.tag == Tag::Segment && t.job == job)
        .map(|t| t.d)
        .collect()
}

#[test]
fn ready_sets_build_and_publish_in_k_unit_steps_and_name_their_facts() {
    let mut e = set_episode(20);
    let ran = run(&mut e, &Logged::new(100));
    let report = ran.report.unwrap();
    // 20 rows and a seal; a claim, 20 rows and the publication; k = 8.
    assert_eq!(unit_polls(&ran.traces, 1), [8, 8, 5]);
    assert_eq!(unit_polls(&ran.traces, 2), [8, 8, 6]);
    let (build, publish) = report.sets[0];
    assert_eq!(
        (build.polls, build.steps, publish.polls, publish.steps),
        (21, 3, 22, 3)
    );
    assert_eq!(report.published, 1);
    let [w] = ran.witnesses[..] else {
        panic!("{:?}", ran.witnesses)
    };
    let set = ran.ring.read(w.set).unwrap();
    assert_eq!(set.facts.len(), 20);
    assert!(set.facts.iter().all(|f| f.reason == Reason::Eligible));
    assert!(w.published_by > 0);
}

#[test]
fn a_late_read_is_published_ineligible_with_its_reason() {
    let mut e = set_episode(2);
    e.plan.sets[0].t_ns = vec![0, 1_000_000];
    let ran = run(&mut e, &Logged::new(100));
    ran.report.unwrap();
    let set = ran.ring.read(ran.witnesses[0].set).unwrap();
    let reasons: Vec<Reason> = set.facts.iter().map(|f| f.reason).collect();
    assert_eq!(reasons, [Reason::InsufficientStartBudget, Reason::Eligible]);
}

#[test]
fn the_worker_s_own_jobs_leave_the_thread_s_fft_plans_as_they_were() {
    std::thread::spawn(|| {
        let mut fft = FftCache;
        fft.spectrum(&[1.0; 300], 512).unwrap();
        let before = (fft.planned_sizes(), fft.cache_hits(), fft.storage_stats());
        let mut e = set_episode(32);
        run(&mut e, &Logged::new(100)).report.unwrap();
        assert_eq!(
            (fft.planned_sizes(), fft.cache_hits(), fft.storage_stats()),
            before
        );
    })
    .join()
    .unwrap();
}

/// A block the full capture channel refused never arrives, so the ingest
/// waiting for it could never run: the episode ends and reports Capacity
/// rather than waiting with no deadline.
#[test]
fn a_refused_capture_block_ends_the_episode_with_capacity() {
    let mut ingest = spec(Kind::Engine(JobKind::Ingest), Some(0), 10, vec![]);
    ingest.arrival = true;
    let mut e = episode(&[], vec![(ingest, Work::Ingest { block: 0 })]);
    e.plan.blocks.push(Due {
        seq: 0,
        begin: 0,
        frames: 128,
        capture_ns: 0,
        due_ns: 0,
        lost: false,
        gap_before: Gap::None,
    });
    e.plan.block_jobs.push(0);
    let report = run_refused(&mut e, &Logged::new(1), 1).report.unwrap();
    assert!(report.ended_early);
    assert!(
        report.capacity[0].contains("capture channel refused 1 block"),
        "{:?}",
        report.capacity
    );
}

/// A reset that destroys a read a ready set needs leaves that row a fact,
/// ineligible for its gone connect, rather than failing the episode.
#[test]
fn a_set_whose_read_a_reset_destroyed_publishes_it_stale() {
    let mut e = set_episode(1);
    let mut reset = spec(Kind::Engine(JobKind::Reset), Some(0), 1, vec![]);
    reset.early = 1;
    e.plan.specs.push(reset);
    e.plan.work.push(Work::Reset {
        connect_gen: 2,
        start: 0,
    });
    e.rx.total.insert(RequestId::new(0, 0), 60);
    e.plan.interleaves.push(Interleave {
        read: 0,
        after_unit: 25,
        control: 3,
        reset: true,
    });
    let ran = run(&mut e, &Logged::new(100));
    let report = ran.report.unwrap();
    assert_eq!(report.published, 1);
    let set = ran.ring.read(ran.witnesses[0].set).unwrap();
    assert_eq!(set.facts[0].reason, Reason::StaleConnect);
    assert_eq!(set.facts[0].request, RequestId::new(0, 0));
}

/// Requirement 5 for the ready-set jobs: each step asks its bound of the units
/// run so far, and each finish checks the total.
#[test]
fn ready_set_steps_ask_their_bound_and_their_finish_checks_it() {
    let mut e = set_episode(20);
    let budget = Logged::new(100);
    run(&mut e, &budget).report.unwrap();
    let sets: Vec<String> = budget
        .log
        .borrow()
        .iter()
        .filter(|l| l.starts_with("ready_set"))
        .cloned()
        .collect();
    assert_eq!(
        sets,
        [
            "ready_set remaining 0",
            "ready_set remaining 8",
            "ready_set remaining 16",
            "ready_set finished 21",
            "ready_set remaining 0",
            "ready_set remaining 8",
            "ready_set remaining 16",
            "ready_set finished 22",
        ]
    );
}

/// A reset that cancels more requests than one drain holds delivers them all.
#[test]
fn a_reset_drains_every_disposition_it_queued() {
    let mut e = episode(
        &[],
        vec![(
            spec(Kind::Engine(JobKind::Reset), Some(0), 1, vec![]),
            Work::Reset {
                connect_gen: 1,
                start: 0,
            },
        )],
    );
    for ordinal in 0..150 {
        let d =
            e.rx.disposition(RequestId::new(0, ordinal), DispositionKind::Cancelled);
        e.rx.queued.push_back(d);
    }
    let report = run(&mut e, &Logged::new(1)).report.unwrap();
    assert_eq!(report.dispositions.len(), 150);
    assert_eq!(report.dispositions[149].id, RequestId::new(0, 149));
}

const TRIAL_JOBS: [Need; 2] = [
    Need {
        job_kind: BoundJob::ReadySetBuild,
        kind: None,
    },
    Need {
        job_kind: BoundJob::ReadySetPublish,
        kind: None,
    },
];

fn trial(sets: usize, slots: u32, budget: &impl Budget) -> runner::TrialPass {
    let mut sweep = vec![0u8; 1 << 16];
    runner::trial_pass(
        &mut Scripted::new(&[]),
        budget,
        runner::TrialSets::new(sets, slots, 40),
        &mut sweep,
    )
    .unwrap()
}

/// Full sets step 8, 8, 8, 8, 1 and 8, 8, 8, 8, 2 through the worker's own
/// loop. Every claim scans the held slots to the last, which the callback
/// acknowledges before the next claim, so none is refused, and every fact
/// runs its whole chain to eligible. The first set and every second after
/// it run swept.
#[test]
fn a_trial_steps_full_sets_in_exact_k_steps_and_hands_each_off() {
    let pass = trial(5, 4, &Frozen::placeholder(&TRIAL_JOBS));
    for (build, publish) in &pass.report.sets {
        assert_eq!((build.polls, build.steps), (33, 5));
        assert_eq!((publish.polls, publish.steps), (34, 5));
        assert!(!build.overrun_at_resume && !build.overrun_at_finish);
        assert!(!publish.overrun_at_resume && !publish.overrun_at_finish);
    }
    assert!(pass.report.capacity.is_empty());
    assert_eq!(pass.report.published, 5);
    assert_eq!(pass.handoffs, 4);
    assert_eq!(pass.swept, 3);
    assert!(pass.traces >= 5 * 10 * 2);
    assert_eq!(pass.callback.sets.len(), 5);
    for (w, _, set) in &pass.callback.sets {
        assert_eq!(w.set.slot, 3, "every claim scanned to the last slot");
        let set = set.as_ref().expect("read back by its generation");
        assert_eq!(set.facts.len(), 32);
        assert!(set.facts.iter().all(|f| f.reason == Reason::Eligible));
    }
    let mut m = [ReadyMeasured::default(); 2];
    runner::absorb(&mut m, &pass).unwrap();
    assert_eq!((m[0].jobs, m[0].units_max, m[0].steps), (5, 33, 25));
    assert_eq!((m[1].jobs, m[1].units_max, m[1].steps), (5, 34, 25));
    assert!(m.iter().all(|x| x.step_polls_max == 8 && x.cold == 3));
}

/// A budget whose bound lookup spins a millisecond of thread CPU: the
/// lookups fall inside a trial step's metered span, as they do in a run's.
struct Spinning(Frozen);

impl Spinning {
    fn spin() {
        let t0 = hfmodem_s1::meter::thread_cpu_ns();
        while hfmodem_s1::meter::thread_cpu_ns() - t0 < 1_000_000 {
            std::hint::spin_loop();
        }
    }
}

impl Budget for Spinning {
    fn remaining(&self, need: Need, polls_done: u64) -> Remaining {
        Self::spin();
        self.0.remaining(need, polls_done)
    }
    fn finished(&self, need: Need, polls: u64) -> Remaining {
        self.0.finished(need, polls)
    }
    fn cancelled(&self, need: Need) -> Remaining {
        self.0.cancelled(need)
    }
}

#[test]
fn a_trial_step_meters_its_bound_lookup_as_a_run_s_does() {
    let pass = trial(1, 1, &Spinning(Frozen::placeholder(&TRIAL_JOBS)));
    for kind in ["ready_set_build", "ready_set_publish"] {
        let seg = pass.report.segments[kind];
        assert_eq!(seg.n, 5);
        assert!(seg.cpu_ns >= 1_000_000, "{kind}: {seg:?}");
    }
}

/// More trials than the trace ring holds: the collection thread drains it,
/// so no trace is refused and the `Ready` send never takes the full path.
#[test]
fn a_trial_longer_than_the_trace_ring_refuses_no_trace() {
    let sets = (runner::TRACE_SLOTS as usize).div_ceil(20) + 10;
    let pass = trial(sets, 2, &Frozen::placeholder(&TRIAL_JOBS));
    assert_eq!(pass.report.trace_dropped, 0);
    assert!(pass.traces > u64::from(runner::TRACE_SLOTS));
}

#[test]
fn a_trial_leaves_the_thread_s_fft_plans_as_they_were() {
    std::thread::spawn(|| {
        let mut fft = FftCache;
        fft.spectrum(&[1.0; 300], 512).unwrap();
        let before = (fft.planned_sizes(), fft.cache_hits(), fft.storage_stats());
        trial(3, 2, &Frozen::placeholder(&TRIAL_JOBS));
        assert_eq!(
            (fft.planned_sizes(), fft.cache_hits(), fft.storage_stats()),
            before
        );
    })
    .join()
    .unwrap();
}

/// The sweep covers twice every L2 the platform reports, or is the fallback
/// where it reports none, as a VM without sysfs cache entries may. On macOS
/// the expectation comes from `sysctl` itself: one size per performance
/// level besides `hw.l2cachesize`, and twice the first level's at least.
#[test]
fn the_sweep_is_twice_every_reported_l2() {
    let (sizes, sweep) = (platform::l2_sizes(), platform::sweep_bytes() as u64);
    if sizes.is_empty() {
        assert_eq!(sweep, platform::SWEEP_FALLBACK);
    }
    assert!(sizes.iter().all(|&s| sweep >= 2 * s), "{sizes:?}: {sweep}");
    if cfg!(target_os = "macos") {
        let sysctl = |name: &str| -> u64 {
            let out = std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", name])
                .output()
                .unwrap();
            String::from_utf8(out.stdout)
                .unwrap()
                .trim()
                .parse()
                .unwrap()
        };
        let levels = sysctl("hw.nperflevels");
        if levels > 0 {
            assert_eq!(sizes.len() as u64, levels + 1, "{sizes:?}");
            assert!(sweep >= 2 * sysctl("hw.perflevel0.l2cachesize"));
        }
    }
}
