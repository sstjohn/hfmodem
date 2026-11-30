// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! An episode lowered, before its host origin, to the preparation thread's
//! job table (S1b design §3.2): S1's releases, state chain, reset-before-
//! ingest edges and deadlines, then S1b's. Request and ready-set jobs are due
//! by `min(map(cutoff), earliest required S - publication_allowance_ns)`;
//! an output release waits for its disposition and every set publishing its
//! verdict, and the submit its slot is needed for waits for it.
use std::collections::BTreeMap;

use hfmodem_engine::boundary::{OpportunityId, PlanRow, RequestId, RxRequest, SampleMap};
use hfmodem_s1::{
    fixture::{Op, s1b::builds_set},
    harness::{self, JobInfo, Loaded},
    model::{Job, JobKind, Release},
    outputs,
};

use crate::{
    edf::{Kind, Spec},
    pace::{self, Due, Result},
};

#[derive(Clone, Debug, PartialEq)]
pub enum Work {
    /// The schedule's block at this index.
    Ingest {
        block: usize,
    },
    Request {
        request: usize,
    },
    /// The outputs of the request job named.
    Release {
        read: usize,
    },
    Commit(RequestId),
    Cancel(RequestId),
    Clear,
    Reset {
        connect_gen: u32,
        start: i64,
    },
    Finish {
        final_sample: i64,
    },
    Build {
        set: usize,
    },
    Publish {
        set: usize,
    },
}

/// One binding's ready set: its rows in reference order, each with its T.
#[derive(Clone, Debug, PartialEq)]
pub struct SetPlan {
    pub opportunity: OpportunityId,
    pub path_id: u32,
    pub rows: Vec<PlanRow>,
    /// `min(map(cutoff), S)` of each row's required request.
    pub t_ns: Vec<i64>,
    pub s_ns: Option<i64>,
    pub through_control_seq: u64,
    pub build: usize,
    pub publish: usize,
}

/// A negative script's control after a returned segment of a read in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interleave {
    pub read: usize,
    pub after_unit: u64,
    pub control: usize,
    pub reset: bool,
}

pub struct Plan {
    pub specs: Vec<Spec>,
    pub work: Vec<Work>,
    pub blocks: Vec<Due>,
    pub block_jobs: Vec<usize>,
    pub requests: Vec<RxRequest>,
    pub sets: Vec<SetPlan>,
    pub interleaves: Vec<Interleave>,
}

/// Host time of a sample instant under an activated map, past its validity
/// too: a deadline may be notional, after the last mapped sample.
pub fn sample_ns(map: &SampleMap, s: i64) -> Result<i64> {
    let scaled = (i128::from(s) - i128::from(map.origin_sample))
        * 1_000_000_000
        * i128::from(map.rate.den());
    let ns = i128::from(map.origin_ns.0) + scaled.div_euclid(i128::from(map.rate.num()));
    i64::try_from(ns).map_err(|_| format!("sample {s} overflows the host clock"))
}

fn info(line: usize, connect: usize) -> JobInfo {
    JobInfo {
        line,
        connect,
        request: None,
        support_end: None,
        cutoff: None,
    }
}

/// Lowers `l`'s script, through `horizon`, under the activated maps: capture
/// instants by the capture map, S by the output map its geometry is checked
/// against (Fixture s1b.rs, `S = Q - margin`, `Q = output_map(D) - notice`).
/// A smoke horizon short of the fixture's drops every line after it and every
/// request whose support runs past it.
pub fn plan(
    l: &Loaded,
    capture: &SampleMap,
    output: &SampleMap,
    session_id: u128,
    horizon: i64,
) -> Result<Plan> {
    let s1b = l.fixture.s1b.as_ref().ok_or("not an S1b fixture")?;
    let mut jobs: Vec<Job> = Vec::new();
    let mut infos: Vec<JobInfo> = Vec::new();
    let mut work = Vec::new();
    let mut requests = Vec::new();
    let mut blocks = Vec::new();
    let mut block_jobs = Vec::new();
    let mut read_of: BTreeMap<RequestId, usize> = BTreeMap::new();
    let mut release_of: BTreeMap<usize, usize> = BTreeMap::new();
    let mut disposition: BTreeMap<RequestId, usize> = BTreeMap::new();
    let mut job_at_seq: BTreeMap<u64, usize> = BTreeMap::new();
    // The state chain, as S1's builder keeps it, by script sequence.
    let mut chain_at: Vec<(u64, usize)> = Vec::new();
    let (mut chain, mut last_ingest, mut last_reset, mut connect) = (None, None, None, 0usize);
    let mut push = |jobs: &mut Vec<Job>,
                    infos: &mut Vec<JobInfo>,
                    kind,
                    release,
                    deps: Vec<usize>,
                    i: JobInfo,
                    w: Work|
     -> usize {
        jobs.push(Job {
            kind,
            release,
            deadline_sample: 0,
            deps,
            segments: Vec::new(),
            request: i.request.map(|r| r.0),
        });
        infos.push(i);
        work.push(w);
        jobs.len() - 1
    };
    let mut at = 0i64;
    for (li, line) in l.fixture.script.iter().enumerate() {
        if line.at_sample > horizon {
            break;
        }
        let chained = |chain: &mut Option<usize>, j: usize, chain_at: &mut Vec<(u64, usize)>| {
            *chain = Some(j);
            chain_at.push((line.seq, j));
        };
        let j = match &line.op {
            Op::Block { frames } => {
                let deps = last_ingest.into_iter().chain(last_reset).collect();
                let j = push(
                    &mut jobs,
                    &mut infos,
                    JobKind::Ingest,
                    Release::Sample(line.at_sample),
                    deps,
                    info(li, connect),
                    Work::Ingest {
                        block: blocks.len(),
                    },
                );
                blocks.push((at, *frames));
                at += i64::from(*frames);
                if at != line.at_sample {
                    return Err(format!("seq {}: a block ends at {at}", line.seq));
                }
                block_jobs.push(j);
                last_ingest = Some(j);
                j
            }
            Op::Request(req) => {
                if req.support.end() > horizon {
                    continue;
                }
                let mut i = info(li, connect);
                i.request = Some((req.id, outputs::params_kind(&req.params)));
                i.support_end = Some(req.support.end());
                i.cutoff = Some(req.cutoff_sample);
                let deps = chain.into_iter().collect();
                let w = Work::Request {
                    request: requests.len(),
                };
                let j = push(
                    &mut jobs,
                    &mut infos,
                    JobKind::Request,
                    Release::Sample(req.release_sample),
                    deps,
                    i.clone(),
                    w,
                );
                chained(&mut chain, j, &mut chain_at);
                requests.push(req.clone());
                read_of.insert(req.id, j);
                let r = push(
                    &mut jobs,
                    &mut infos,
                    JobKind::Release,
                    Release::Completion(j),
                    vec![j],
                    i,
                    Work::Release { read: j },
                );
                release_of.insert(j, r);
                j
            }
            Op::Commit(id) | Op::Cancel(id) => {
                if !read_of.contains_key(id) {
                    continue;
                }
                let w = match line.op {
                    Op::Commit(_) => Work::Commit(*id),
                    _ => Work::Cancel(*id),
                };
                let deps = chain.into_iter().collect();
                let j = push(
                    &mut jobs,
                    &mut infos,
                    JobKind::State,
                    Release::Sample(line.at_sample),
                    deps,
                    info(li, connect),
                    w,
                );
                chained(&mut chain, j, &mut chain_at);
                disposition.insert(*id, j);
                j
            }
            Op::ClearMemory => {
                let deps = chain.into_iter().collect();
                let j = push(
                    &mut jobs,
                    &mut infos,
                    JobKind::State,
                    Release::Sample(line.at_sample),
                    deps,
                    info(li, connect),
                    Work::Clear,
                );
                chained(&mut chain, j, &mut chain_at);
                j
            }
            Op::Reset { connect_gen, start } => {
                connect += 1;
                let deps = (0..jobs.len()).collect();
                let j = push(
                    &mut jobs,
                    &mut infos,
                    JobKind::Reset,
                    Release::Sample(line.at_sample),
                    deps,
                    info(li, connect),
                    Work::Reset {
                        connect_gen: *connect_gen,
                        start: *start,
                    },
                );
                last_reset = Some(j);
                chained(&mut chain, j, &mut chain_at);
                j
            }
            Op::Eof { final_sample } => push(
                &mut jobs,
                &mut infos,
                JobKind::Finish,
                Release::Sample(*final_sample),
                last_ingest.into_iter().collect(),
                info(li, connect),
                Work::Finish {
                    final_sample: *final_sample,
                },
            ),
            Op::UOp { .. } => continue,
            Op::Fault { .. } | Op::HostNs(_) => {
                return Err(format!(
                    "seq {}: script faults and host time are the probes' (B9)",
                    line.seq
                ));
            }
        };
        job_at_seq.insert(line.seq, j);
    }
    harness::resolve(&mut jobs, &infos, l)?;

    let ns = |s: i64| sample_ns(capture, s);
    let mut specs: Vec<Spec> = Vec::with_capacity(jobs.len());
    for (j, job) in jobs.iter().enumerate() {
        let arrival = job.kind == JobKind::Ingest;
        specs.push(Spec {
            kind: Kind::Engine(job.kind),
            release: match job.release {
                Release::Sample(s) => Some(ns(s)?),
                Release::Completion(_) => None,
            },
            deadline: ns(job.deadline_sample)?,
            deps: job.deps.clone(),
            request: job.request,
            arrival,
            early: 0,
        });
        debug_assert_eq!(arrival, matches!(work[j], Work::Ingest { .. }));
    }
    let schedule = pace::schedule(capture, &blocks, &s1b.faults)?;

    let geometry_s = |o: &OpportunityId| -> Result<Option<i64>> {
        let Some(opp) = s1b
            .ledger
            .opportunities
            .iter()
            .find(|x| x.opportunity_id == *o)
        else {
            return Ok(None);
        };
        let Some(g) = opp.geometry_id.and_then(|g| s1b.ledger.geometry.get(&g)) else {
            return Ok(None);
        };
        let at = i128::from(g.s_ns) + i128::from(output.origin_ns.0);
        i64::try_from(at)
            .map(Some)
            .map_err(|_| "S overflows the host clock".into())
    };
    let allowance = i64::try_from(s1b.publication_allowance_ns).map_err(|e| e.to_string())?;
    let rows: BTreeMap<u64, PlanRow> = l
        .fixture
        .plans
        .as_ref()
        .map(|(rows, _)| rows.iter().map(|r| (r.plan_id, *r)).collect())
        .unwrap_or_default();
    let mut sets = Vec::new();
    for b in &s1b.plans.bindings {
        let set_rows: Vec<PlanRow> = b
            .row_order
            .iter()
            .map(|id| {
                rows.get(id)
                    .copied()
                    .ok_or(format!("binding names plan {id}"))
            })
            .collect::<Result<_>>()?;
        if !builds_set(b, &set_rows, |id| read_of.contains_key(id)) {
            // Past a smoke horizon, or a binding with nothing to decide.
            continue;
        }
        let reads: Vec<usize> = set_rows
            .iter()
            .map(|r| read_of[&r.required_request])
            .collect();
        let s_ns = geometry_s(&b.opportunity_id)?;
        let opp = s1b
            .ledger
            .opportunities
            .iter()
            .find(|x| x.opportunity_id == b.opportunity_id);
        let cutoff = match opp.and_then(|o| o.support_cutoff) {
            Some(c) => ns(c)?,
            None => reads
                .iter()
                .map(|&j| ns(infos[j].cutoff.unwrap()))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .max()
                .unwrap(),
        };
        let deadline = s_ns.map_or(cutoff, |s| cutoff.min(s - allowance));
        let t_ns = reads
            .iter()
            .map(|&j| {
                let c = ns(infos[j].cutoff.unwrap())?;
                Ok(s_ns.map_or(c, |s| c.min(s)))
            })
            .collect::<Result<_>>()?;
        // The control watermark: the chain as it stood at the required seq.
        let watermark = chain_at
            .iter()
            .rev()
            .find(|(seq, _)| *seq <= b.required_control_seq)
            .map(|x| x.1);
        let mut deps = reads.clone();
        deps.extend(watermark);
        let build = specs.len();
        let publish = build + 1;
        let set = sets.len();
        for (kind, deps, w) in [
            (Kind::ReadySetBuild, deps, Work::Build { set }),
            (Kind::ReadySetPublish, vec![build], Work::Publish { set }),
        ] {
            specs.push(Spec {
                kind,
                release: None,
                deadline,
                deps,
                request: None,
                arrival: false,
                early: 0,
            });
            work.push(w);
        }
        for &j in &reads {
            specs[j].deadline = specs[j].deadline.min(deadline);
            specs[release_of[&j]].deps.push(publish);
        }
        let mut opportunity = b.opportunity_id;
        opportunity.session_id = session_id;
        sets.push(SetPlan {
            opportunity,
            path_id: b.path_id,
            rows: set_rows,
            t_ns,
            s_ns,
            through_control_seq: b.required_control_seq,
            build,
            publish,
        });
    }
    for life in &s1b.lifetimes {
        let Some(&read) = read_of.get(&life.request) else {
            continue;
        };
        let release = release_of[&read];
        specs[release].deadline = ns(life.release_deadline_sample)?;
        specs[release].deps.extend(disposition.get(&life.request));
        if let Some(&submit) = life.capacity_submit_seq.and_then(|s| job_at_seq.get(&s)) {
            specs[submit].deps.push(release);
        }
    }
    let mut interleaves = Vec::new();
    for x in &s1b.interleavings {
        let (Some(&read), Some(&control)) =
            (read_of.get(&x.request), job_at_seq.get(&x.script_seq))
        else {
            return Err(format!(
                "interleaving at seq {} names no planned job",
                x.script_seq
            ));
        };
        // The control acts on the read it follows, as its next chained line, and
        // its action is the line's: anything else would wait on itself.
        let acts = match &work[control] {
            Work::Reset { .. } => x.reset,
            Work::Cancel(id) => !x.reset && *id == x.request,
            _ => false,
        };
        if !acts {
            return Err(format!(
                "interleaving at seq {}: its line is not a {} of {:?}",
                x.script_seq,
                if x.reset { "reset" } else { "cancel" },
                x.request
            ));
        }
        let at = chain_at.iter().position(|c| c.1 == read).unwrap();
        if chain_at.get(at + 1).map(|c| c.1) != Some(control) {
            return Err(format!(
                "interleaving at seq {}: its line is not the next control after {:?}'s request",
                x.script_seq, x.request
            ));
        }
        // The control waits for the read's returned segment, not its end;
        // whatever the chain puts behind the control still waits for the end.
        // A reset destroys the read, so its outputs' release cannot precede it.
        let destroyed = x.reset.then(|| release_of[&read]);
        specs[control]
            .deps
            .retain(|&d| d != read && Some(d) != destroyed);
        specs[control].early += 1;
        let behind: Vec<usize> = (0..specs.len())
            .filter(|&j| specs[j].deps.contains(&control))
            .collect();
        for j in behind {
            specs[j].deps.push(read);
        }
        interleaves.push(Interleave {
            read,
            after_unit: x.after_unit,
            control,
            reset: x.reset,
        });
    }
    acyclic(&specs)?;
    Ok(Plan {
        specs,
        work,
        blocks: schedule,
        block_jobs,
        requests,
        sets,
        interleaves,
    })
}

/// Every job can finish: no dependency cycle, early edges aside.
fn acyclic(specs: &[Spec]) -> Result<()> {
    let mut left: Vec<usize> = specs.iter().map(|s| s.deps.len()).collect();
    let mut dependents = vec![Vec::new(); specs.len()];
    for (j, s) in specs.iter().enumerate() {
        for &d in &s.deps {
            dependents[d].push(j);
        }
    }
    let mut ready: Vec<usize> = (0..specs.len()).filter(|&j| left[j] == 0).collect();
    let mut seen = 0;
    while let Some(j) = ready.pop() {
        seen += 1;
        for &d in &dependents[j] {
            left[d] -= 1;
            if left[d] == 0 {
                ready.push(d);
            }
        }
    }
    if seen < specs.len() {
        return Err(format!(
            "{} jobs wait on a dependency cycle",
            specs.len() - seen
        ));
    }
    Ok(())
}
