// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The CPU2 model (S1 design §5.3): measured segments replayed on one
//! simulated core on the tape clock, earliest deadline first, nonpreemptive.
//!
//! Ties between equal deadlines go by original release, S1's rule and the
//! gate definition. First in, first out by latest move to ready is replayed
//! beside it for the operator's ruling on gate (b); it is not adopted.
//!
//! Time is kept in ticks of a third of a nanosecond, so a 48 kHz sample
//! (62,500 ticks) and a measured nanosecond (3 ticks) are both exact.

use std::{cmp::Reverse, collections::BinaryHeap};

use hfmodem_engine::boundary::RequestId;

pub const TICKS_PER_SAMPLE: i64 = 62_500;
pub const TICKS_PER_NS: i64 = 3;
/// Gates (a) and (b): 2 ms.
pub const LIMIT_TICKS: i64 = 2_000_000 * TICKS_PER_NS;

pub fn ticks(sample: i64) -> i64 {
    sample * TICKS_PER_SAMPLE
}

pub fn ns(ticks: i64) -> f64 {
    ticks as f64 / TICKS_PER_NS as f64
}

/// In the design's table order, which breaks ties after deadline and release.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum JobKind {
    Ingest,
    Reset,
    Release,
    Request,
    State,
    Finish,
}

impl JobKind {
    pub const ALL: [Self; 6] = [
        Self::Ingest,
        Self::Reset,
        Self::Release,
        Self::Request,
        Self::State,
        Self::Finish,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Ingest => "ingest",
            Self::Reset => "reset",
            Self::Release => "release",
            Self::Request => "request",
            Self::State => "state",
            Self::Finish => "finish",
        }
    }
}

/// What orders ready jobs of equal deadline, ahead of table order and request ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieBreak {
    /// The job's original release (S1 design §5.3).
    Release,
    /// The job's latest move to ready, so a job ending a segment queues
    /// behind those already waiting, as SCHED_FIFO requeues a yielding thread.
    ReadyFifo,
}

impl TieBreak {
    pub const ALL: [Self; 2] = [Self::Release, Self::ReadyFifo];

    pub fn name(self) -> &'static str {
        match self {
            Self::Release => "release",
            Self::ReadyFifo => "ready-fifo",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Release {
    Sample(i64),
    /// When this job finishes: an outputs release follows its verdict.
    Completion(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    pub kind: JobKind,
    pub release: Release,
    pub deadline_sample: i64,
    pub deps: Vec<usize>,
    /// Measured CPU of each metered call, in order.
    pub segments: Vec<u64>,
    pub request: Option<RequestId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Executed {
    pub job: usize,
    pub start: i64,
    pub end: i64,
    /// Measured call CPU, without the dispatch charge.
    pub cpu_ns: u64,
    /// Dispatch less the latest transition to ready.
    pub ready_age: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    pub tie_break: TieBreak,
    pub executed: Vec<Executed>,
    pub release: Vec<i64>,
    pub finish: Vec<i64>,
    pub dispatch_ns: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelError {
    EmptyJob(usize),
    BadReference(usize),
    /// A dependency cycle or an unreleasable job.
    Unscheduled {
        done: usize,
        jobs: usize,
    },
}

/// The dispatch order of a ready job: deadline, then the tie-break's time, then
/// table order, request ID and job index. The S1b runner's actual EDF orders by
/// this same key, with its own kinds and clock.
pub type Order<K> = (i64, i64, K, Option<RequestId>, usize);

pub fn order<K: Ord>(
    deadline: i64,
    release: i64,
    ready: i64,
    kind: K,
    request: Option<RequestId>,
    job: usize,
    tie: TieBreak,
) -> Order<K> {
    let at = match tie {
        TieBreak::Release => release,
        TieBreak::ReadyFifo => ready,
    };
    (deadline, at, kind, request, job)
}

type Key = Order<JobKind>;

pub fn simulate(jobs: &[Job], dispatch_ns: u64, tie: TieBreak) -> Result<Schedule, ModelError> {
    let n = jobs.len();
    let mut dependents = vec![Vec::new(); n];
    let mut deps_left = vec![0usize; n];
    let mut release = vec![None; n];
    for (j, job) in jobs.iter().enumerate() {
        if job.segments.is_empty() {
            return Err(ModelError::EmptyJob(j));
        }
        let mut deps = job.deps.clone();
        match job.release {
            Release::Sample(s) => release[j] = Some(ticks(s)),
            Release::Completion(k) => deps.push(k),
        }
        deps.sort_unstable();
        deps.dedup();
        for &d in &deps {
            if d >= n || d == j {
                return Err(ModelError::BadReference(j));
            }
            dependents[d].push(j);
        }
        deps_left[j] = deps.len();
    }
    let key = |j: usize, release: i64, ready: i64| -> Key {
        order(
            ticks(jobs[j].deadline_sample),
            release,
            ready,
            jobs[j].kind,
            jobs[j].request,
            j,
            tie,
        )
    };
    let mut pending: BinaryHeap<Reverse<(i64, usize)>> = (0..n)
        .filter(|&j| deps_left[j] == 0)
        .filter_map(|j| release[j].map(|r| Reverse((r, j))))
        .collect();
    let mut ready: BinaryHeap<Reverse<Key>> = BinaryHeap::new();
    let mut ready_since = vec![0i64; n];
    let mut deps_done = vec![i64::MIN; n];
    let mut next = vec![0usize; n];
    let mut finish = vec![0i64; n];
    let mut executed = Vec::with_capacity(jobs.iter().map(|j| j.segments.len()).sum());
    let (mut t, mut done) = (0i64, 0usize);
    loop {
        while let Some(&Reverse((r, j))) = pending.peek() {
            if r > t {
                break;
            }
            pending.pop();
            ready_since[j] = r.max(deps_done[j]);
            ready.push(Reverse(key(j, r, ready_since[j])));
        }
        let Some(Reverse(k)) = ready.pop() else {
            match pending.peek() {
                Some(&Reverse((r, _))) => {
                    t = r;
                    continue;
                }
                None => break,
            }
        };
        let j = k.4;
        let cpu_ns = jobs[j].segments[next[j]];
        let end = t + (cpu_ns + dispatch_ns) as i64 * TICKS_PER_NS;
        executed.push(Executed {
            job: j,
            start: t,
            end,
            cpu_ns,
            ready_age: t - ready_since[j],
        });
        t = end;
        next[j] += 1;
        if next[j] < jobs[j].segments.len() {
            ready_since[j] = t;
            ready.push(Reverse(key(j, release[j].unwrap(), t)));
            continue;
        }
        finish[j] = t;
        done += 1;
        for &d in &dependents[j] {
            deps_left[d] -= 1;
            deps_done[d] = deps_done[d].max(t);
            if jobs[d].release == Release::Completion(j) {
                release[d] = Some(t);
            }
            if deps_left[d] == 0 {
                pending.push(Reverse((release[d].unwrap(), d)));
            }
        }
    }
    if done < n {
        return Err(ModelError::Unscheduled { done, jobs: n });
    }
    Ok(Schedule {
        tie_break: tie,
        executed,
        release: release.into_iter().map(Option::unwrap).collect(),
        finish,
        dispatch_ns,
    })
}

/// A gate's verdict and its worst case, in ticks, with the job it fell on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gate {
    pub pass: bool,
    pub worst: i64,
    pub job: Option<usize>,
}

/// Gate (d)'s worst window: demand less the window's length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Demand {
    pub pass: bool,
    pub worst_excess: i64,
    pub window: Option<(i64, i64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gates {
    /// (a) every segment, dispatch charge included, at most 2 ms.
    pub segment: Gate,
    /// (b) every ready age at most 2 ms.
    pub ready_age: Gate,
    /// Dispatches that waited past 2 ms over the whole run, by `JobKind as usize`.
    pub long_waits: [usize; JobKind::ALL.len()],
    /// (c) no job finishes after its deadline; `worst` is the largest lateness.
    pub deadline: Gate,
    pub late_jobs: usize,
    /// (d) the processor-demand check.
    pub demand: Demand,
    /// (e) CPU executed past the horizon: unfinished work of released jobs.
    pub horizon: Gate,
}

impl Gates {
    pub fn pass(&self) -> bool {
        self.segment.pass
            && self.ready_age.pass
            && self.deadline.pass
            && self.demand.pass
            && self.horizon.pass
    }
}

fn worst(values: impl Iterator<Item = (i64, usize)>, limit: i64) -> Gate {
    let (worst, job) = values.fold(
        (i64::MIN, None),
        |(w, j), (v, k)| {
            if v > w { (v, Some(k)) } else { (w, j) }
        },
    );
    Gate {
        pass: worst <= limit,
        worst: worst.max(0),
        job,
    }
}

/// CPU executed after `at` by jobs released at or before `at`.
pub fn debt(s: &Schedule, at: i64) -> i64 {
    s.executed
        .iter()
        .filter(|e| s.release[e.job] <= at && e.end > at)
        .map(|e| e.end - e.start.max(at))
        .sum()
}

pub fn gates(jobs: &[Job], s: &Schedule, horizon_sample: i64) -> Gates {
    let dispatch = s.dispatch_ns as i64 * TICKS_PER_NS;
    let segment = worst(
        s.executed.iter().map(|e| (e.end - e.start, e.job)),
        LIMIT_TICKS,
    );
    let ready_age = worst(s.executed.iter().map(|e| (e.ready_age, e.job)), LIMIT_TICKS);
    let mut long_waits = [0; JobKind::ALL.len()];
    for e in s.executed.iter().filter(|e| e.ready_age > LIMIT_TICKS) {
        long_waits[jobs[e.job].kind as usize] += 1;
    }
    let lateness = |j: usize| s.finish[j] - ticks(jobs[j].deadline_sample);
    let deadline = worst((0..jobs.len()).map(|j| (lateness(j), j)), 0);
    let late_jobs = (0..jobs.len()).filter(|&j| lateness(j) > 0).count();
    let cost: Vec<i64> = jobs
        .iter()
        .map(|j| {
            j.segments
                .iter()
                .map(|&c| c as i64 * TICKS_PER_NS + dispatch)
                .sum()
        })
        .collect();
    let longest: Vec<i64> = jobs
        .iter()
        .map(|j| {
            j.segments
                .iter()
                .max()
                .map_or(0, |&c| c as i64 * TICKS_PER_NS + dispatch)
        })
        .collect();
    let horizon = ticks(horizon_sample);
    let past = s
        .executed
        .iter()
        .filter(|e| e.end > horizon)
        .map(|e| e.end - e.start.max(horizon))
        .sum::<i64>();
    Gates {
        segment,
        ready_age,
        long_waits,
        deadline,
        late_jobs,
        demand: demand(jobs, &s.release, &cost, &longest),
        horizon: Gate {
            pass: past == 0,
            worst: past,
            job: None,
        },
    }
}

/// The nonpreemptive EDF processor-demand test: over every window `[r, d]`
/// from a release to a later deadline holding at least one job, the CPU of jobs
/// released at or after `r` with deadline at or before `d`, plus the longest
/// segment of a job released before `r` and due after `d`, which can be
/// running when the window opens, against `d − r`. A job released inside the
/// window with a later deadline cannot block it: EDF prefers the window's jobs
/// whenever both are ready.
fn demand(jobs: &[Job], release: &[i64], cost: &[i64], longest: &[i64]) -> Demand {
    let mut by_deadline: Vec<(i64, i64, i64, i64)> = (0..jobs.len())
        .map(|j| {
            (
                ticks(jobs[j].deadline_sample),
                release[j],
                cost[j],
                longest[j],
            )
        })
        .collect();
    by_deadline.sort_by_key(|x| x.0);
    let mut releases: Vec<i64> = release.to_vec();
    releases.sort_unstable();
    releases.dedup();
    let mut blocking = vec![0i64; jobs.len() + 1];
    let mut out = Demand {
        pass: true,
        worst_excess: i64::MIN,
        window: None,
    };
    for &r in &releases {
        for i in (0..by_deadline.len()).rev() {
            let (_, rel, _, long) = by_deadline[i];
            blocking[i] = blocking[i + 1].max(if rel < r { long } else { 0 });
        }
        let (mut acc, mut any, mut i) = (0i64, false, 0usize);
        while i < by_deadline.len() {
            let d = by_deadline[i].0;
            while i < by_deadline.len() && by_deadline[i].0 == d {
                if by_deadline[i].1 >= r {
                    acc += by_deadline[i].2;
                    any = true;
                }
                i += 1;
            }
            if any && d > r {
                let excess = acc + blocking[i] - (d - r);
                if excess > out.worst_excess {
                    out.worst_excess = excess;
                    out.window = Some((r, d));
                }
            }
        }
    }
    out.pass = out.worst_excess <= 0;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(kind: JobKind, release: i64, deadline: i64, deps: &[usize], segs: &[u64]) -> Job {
        Job {
            kind,
            release: Release::Sample(release),
            deadline_sample: deadline,
            deps: deps.to_vec(),
            segments: segs.to_vec(),
            request: None,
        }
    }

    #[test]
    fn earliest_deadline_first_with_table_order_ties() {
        let jobs = [
            job(JobKind::Request, 0, 100, &[], &[1_000]),
            job(JobKind::Ingest, 0, 100, &[], &[2_000]),
            job(JobKind::Ingest, 0, 50, &[], &[3_000]),
        ];
        let s = simulate(&jobs, 10, TieBreak::Release).unwrap();
        let order: Vec<usize> = s.executed.iter().map(|e| e.job).collect();
        assert_eq!(order, [2, 1, 0]);
        assert_eq!(s.executed[0].end, 3_010 * 3);
        assert_eq!(s.finish[0], (3_010 + 2_010 + 1_010) * 3);
    }

    #[test]
    fn segments_are_nonpreemptible_and_ages_run_from_the_latest_transition() {
        let jobs = [
            job(JobKind::Request, 0, 10_000, &[], &[100_000, 100_000]),
            job(JobKind::Ingest, 1, 2, &[], &[10]),
        ];
        let s = simulate(&jobs, 0, TieBreak::Release).unwrap();
        let order: Vec<usize> = s.executed.iter().map(|e| e.job).collect();
        assert_eq!(order, [0, 1, 0]);
        assert_eq!(s.executed[1].ready_age, 100_000 * 3 - ticks(1));
        assert_eq!(s.executed[2].ready_age, 10 * 3);
        let g = gates(&jobs, &s, 10_000);
        assert!(!g.deadline.pass && g.late_jobs == 1);
    }

    #[test]
    fn equal_deadlines_go_by_release_or_by_latest_move_to_ready() {
        let jobs = [
            job(JobKind::Request, 0, 1_000, &[], &[500_000; 20]),
            job(JobKind::Release, 1, 1_000, &[], &[1_000]),
        ];
        let by_release = simulate(&jobs, 0, TieBreak::Release).unwrap();
        let fifo = simulate(&jobs, 0, TieBreak::ReadyFifo).unwrap();
        let place = |s: &Schedule| s.executed.iter().position(|e| e.job == 1).unwrap();
        assert_eq!(place(&by_release), 20);
        assert_eq!(place(&fifo), 1);
        assert_eq!(fifo.executed[1].ready_age, 500_000 * 3 - ticks(1));
        assert_eq!(by_release.finish, [10_000_000 * 3, 10_001_000 * 3]);
        assert_eq!(fifo.finish, [10_001_000 * 3, 501_000 * 3]);
        let (a, b) = (gates(&jobs, &by_release, 1_000), gates(&jobs, &fifo, 1_000));
        assert!(!a.ready_age.pass && a.ready_age.job == Some(1));
        assert_eq!(a.long_waits[JobKind::Release as usize], 1);
        assert!(b.pass(), "{b:?}");
        assert_eq!(b.long_waits, [0; 6]);
        assert!(a.deadline.pass && a.demand.pass && a.horizon.pass);
    }

    #[test]
    fn a_release_job_is_released_by_its_request_and_dependencies_hold() {
        let mut jobs = vec![
            job(JobKind::Ingest, 10, 20, &[], &[50]),
            job(JobKind::Request, 0, 30, &[0], &[100, 200]),
            job(JobKind::Release, 0, 40, &[], &[5]),
        ];
        jobs[2].release = Release::Completion(1);
        let s = simulate(&jobs, 0, TieBreak::Release).unwrap();
        assert_eq!(s.executed[0].job, 0);
        assert_eq!(s.executed[0].start, ticks(10));
        assert_eq!(s.release[2], s.finish[1]);
        assert_eq!(s.executed.last().unwrap().ready_age, 0);
        jobs[0].deps = vec![2];
        assert!(matches!(
            simulate(&jobs, 0, TieBreak::Release),
            Err(ModelError::Unscheduled { .. })
        ));
    }

    #[test]
    fn gates_measure_segments_demand_and_the_horizon() {
        let ms = 1_000_000u64;
        let jobs = [
            job(JobKind::Request, 0, 96, &[], &[ms]),
            job(JobKind::Request, 0, 96, &[], &[ms]),
        ];
        let s = simulate(&jobs, 0, TieBreak::Release).unwrap();
        let g = gates(&jobs, &s, 200);
        assert!(g.pass(), "{g:?}");
        assert_eq!(g.segment.worst, ms as i64 * 3);
        let tight = [
            job(JobKind::Request, 0, 48, &[], &[ms]),
            job(JobKind::Request, 0, 48, &[], &[3 * ms]),
        ];
        let s = simulate(&tight, 0, TieBreak::Release).unwrap();
        let g = gates(&tight, &s, 48);
        assert!(!g.segment.pass && !g.demand.pass && !g.deadline.pass && !g.horizon.pass);
        assert_eq!(g.demand.window, Some((0, ticks(48))));
        assert_eq!(g.demand.worst_excess, 4 * ms as i64 * 3 - ticks(48));
        assert_eq!(g.horizon.worst, 4 * ms as i64 * 3 - ticks(48));
        assert_eq!(debt(&s, ticks(48)), g.horizon.worst);
    }

    #[test]
    fn blocking_counts_only_segments_already_released() {
        // An ingest window [0, 128] and a 30 ms segment released later with a
        // later deadline: EDF never runs it ahead of the ingest, so no blocking.
        let jobs = [
            job(JobKind::Ingest, 0, 128, &[], &[10_000]),
            job(JobKind::Request, 1_000, 100_000, &[], &[30_000_000]),
        ];
        let s = simulate(&jobs, 0, TieBreak::Release).unwrap();
        let g = gates(&jobs, &s, 100_000);
        assert!(g.demand.pass && g.deadline.pass, "{g:?}");
        // An ingest released while it may be running is blocked by it.
        let jobs = [
            job(JobKind::Ingest, 0, 128, &[], &[10_000]),
            job(JobKind::Request, 1_000, 100_000, &[], &[30_000_000]),
            job(JobKind::Ingest, 1_100, 1_228, &[], &[10_000]),
        ];
        let s = simulate(&jobs, 0, TieBreak::Release).unwrap();
        let g = gates(&jobs, &s, 100_000);
        assert_eq!(g.demand.window, Some((ticks(1_100), ticks(1_228))));
        assert_eq!(
            g.demand.worst_excess,
            (10_000 + 30_000_000) * 3 - ticks(128)
        );
        assert!(!g.demand.pass && !g.deadline.pass);
    }
}
