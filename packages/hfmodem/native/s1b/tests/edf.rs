// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The actual EDF dispatcher on a virtual clock (S1b design §3.2, §6): the
//! same order as S1's CPU2 model under both gate (b) tie-breaks, with its
//! dependencies, actual arrival, ready ages and early edges.
use hfmodem_engine::boundary::RequestId;
use hfmodem_s1::model::{self, Job, JobKind, Release, TieBreak};
use hfmodem_s1b::edf::{Cause, Edf, Kind, Spec, State};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

/// Jobs of every kind, releases and deadlines in samples, earlier-job
/// dependencies, some released by a completion, each with segments.
fn jobs(seed: u64) -> Vec<Job> {
    let mut r = Lcg(seed);
    let mut jobs: Vec<Job> = Vec::new();
    for j in 0..40 {
        let kind = JobKind::ALL[r.next(6) as usize];
        let completion = j > 0 && r.next(4) == 0;
        let release = if completion {
            Release::Completion(r.next(j as u64) as usize)
        } else {
            Release::Sample(r.next(20) as i64 * 64)
        };
        let mut deps: Vec<usize> = Vec::new();
        if !completion && j > 0 {
            for _ in 0..r.next(3) {
                deps.push(r.next(j as u64) as usize);
            }
        }
        jobs.push(Job {
            kind,
            release,
            // Few distinct deadlines, so ties are common.
            deadline_sample: r.next(4) as i64 * 2_000,
            deps,
            segments: (0..1 + r.next(4))
                .map(|_| 5_000 + r.next(4) * 20_000)
                .collect(),
            request: (kind == JobKind::Request).then(|| RequestId::new(1, j as u32)),
        });
    }
    jobs
}

fn specs(jobs: &[Job]) -> Vec<Spec> {
    jobs.iter()
        .map(|j| {
            let mut deps = j.deps.clone();
            if let Release::Completion(k) = j.release {
                deps.push(k);
            }
            Spec {
                kind: Kind::Engine(j.kind),
                release: match j.release {
                    Release::Sample(s) => Some(model::ticks(s)),
                    Release::Completion(_) => None,
                },
                deadline: model::ticks(j.deadline_sample),
                deps,
                request: j.request,
                arrival: false,
                early: 0,
            }
        })
        .collect()
}

/// The dispatcher driven as the worker drives it, each segment costing its
/// measured CPU on the model's clock.
fn run(jobs: &[Job], tie: TieBreak) -> Vec<(usize, i64, i64)> {
    let mut e = Edf::new(specs(jobs), tie).unwrap();
    let mut next = vec![0; jobs.len()];
    let (mut t, mut out) = (0i64, Vec::new());
    while !e.all_done() {
        let Some(d) = e.pop(t) else {
            t = e.next_release().expect("a job can always be released");
            continue;
        };
        let j = d.job;
        let end = t + jobs[j].segments[next[j]] as i64 * model::TICKS_PER_NS;
        out.push((j, t, t - d.ready_since));
        t = end;
        next[j] += 1;
        if next[j] < jobs[j].segments.len() {
            e.yielded(j, t).unwrap();
        } else {
            e.complete(j, t).unwrap();
        }
    }
    out
}

#[test]
fn actual_dispatch_follows_the_model_under_both_tie_breaks() {
    let mut differ = 0;
    for seed in 0..200 {
        let jobs = jobs(seed);
        let mut orders = Vec::new();
        for tie in TieBreak::ALL {
            let s = model::simulate(&jobs, 0, tie).unwrap();
            let want: Vec<(usize, i64, i64)> = s
                .executed
                .iter()
                .map(|x| (x.job, x.start, x.ready_age))
                .collect();
            let got = run(&jobs, tie);
            assert_eq!(got, want, "seed {seed}, {}", tie.name());
            orders.push(got);
        }
        differ += usize::from(orders[0] != orders[1]);
    }
    // The tie-breaks are distinguishable on these scripts, or the check is empty.
    assert!(differ > 0);
}

fn spec(kind: JobKind, release: Option<i64>, deadline: i64, deps: Vec<usize>) -> Spec {
    Spec {
        kind: Kind::Engine(kind),
        release,
        deadline,
        deps,
        request: None,
        arrival: false,
        early: 0,
    }
}

#[test]
fn delayed_capture_runs_only_once_arrived_and_keeps_its_deadline() {
    let mut ingest = spec(JobKind::Ingest, Some(100), 1_000, vec![]);
    ingest.arrival = true;
    let mut e = Edf::new(vec![ingest], TieBreak::Release).unwrap();
    assert_eq!(e.pop(400), None);
    assert_eq!(e.next_release(), None);
    e.arrived(0, 500);
    assert_eq!(e.next_release(), Some(500));
    let d = e.pop(500).unwrap();
    assert_eq!((d.job, d.ready_since, d.cause), (0, 500, Cause::Support));
    assert_eq!(e.spec(0).deadline, 1_000);
}

#[test]
fn ready_age_restarts_after_every_yield() {
    let mut e = Edf::new(
        vec![spec(JobKind::Request, Some(0), 10, vec![])],
        TieBreak::Release,
    )
    .unwrap();
    assert_eq!(e.pop(5).unwrap().ready_since, 0);
    e.yielded(0, 7).unwrap();
    let d = e.pop(9).unwrap();
    assert_eq!((d.ready_since, d.cause), (7, Cause::Yield));
}

#[test]
fn a_dependency_holds_a_job_however_early_its_deadline() {
    let mut e = Edf::new(
        vec![
            spec(JobKind::Request, Some(0), 100, vec![]),
            spec(JobKind::State, Some(0), 1, vec![0]),
        ],
        TieBreak::Release,
    )
    .unwrap();
    assert_eq!(e.pop(0).unwrap().job, 0);
    assert_eq!(e.pop(0), None);
    e.complete(0, 3).unwrap();
    let d = e.pop(3).unwrap();
    assert_eq!((d.job, d.cause), (1, Cause::Dependency));
}

#[test]
fn an_early_edge_releases_a_control_while_its_read_is_parked() {
    let mut control = spec(JobKind::State, Some(0), 1, vec![]);
    control.early = 1;
    let mut e = Edf::new(
        vec![spec(JobKind::Request, Some(0), 100, vec![]), control],
        TieBreak::Release,
    )
    .unwrap();
    assert_eq!(e.pop(0).unwrap().job, 0);
    e.park(0).unwrap();
    assert_eq!(e.pop(0), None);
    e.met(1, 2);
    assert_eq!(e.pop(2).unwrap().job, 1);
    e.complete(1, 4).unwrap();
    assert_eq!(e.state(0), State::Parked);
    e.resume(0, 4).unwrap();
    assert_eq!(e.pop(4).unwrap().job, 0);
    assert!(e.yielded(1, 5).is_err());
}

#[test]
fn ready_set_jobs_order_after_engine_jobs_of_the_same_deadline_and_time() {
    let mut build = spec(JobKind::Finish, Some(0), 10, vec![]);
    build.kind = Kind::ReadySetBuild;
    let mut e = Edf::new(
        vec![build, spec(JobKind::Finish, Some(0), 10, vec![])],
        TieBreak::Release,
    )
    .unwrap();
    assert_eq!(e.pop(0).unwrap().job, 1);
    assert_eq!(e.pop(0).unwrap().job, 0);
}

#[test]
fn a_job_its_dependency_releases_is_ready_by_dependency() {
    let mut e = Edf::new(
        vec![
            spec(JobKind::Request, Some(0), 100, vec![]),
            spec(JobKind::Release, None, 100, vec![0]),
        ],
        TieBreak::Release,
    )
    .unwrap();
    assert_eq!(e.pop(0).unwrap().job, 0);
    e.complete(0, 3).unwrap();
    let d = e.pop(3).unwrap();
    assert_eq!((d.job, d.ready_since, d.cause), (1, 3, Cause::Dependency));
}
