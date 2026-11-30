// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Host pacing (S1b design §3.1): the episode's maps moved to its host
//! origin, capture delivery due at absolute instants from integer rational
//! conversion, and the arm, recheck, wait protocol every thread waits by.
use hfmodem_engine::boundary::{Gap, MonoNs, SampleMap};
use hfmodem_s1::fixture::s1b::{Calibration, FaultAction, FaultRow};

use crate::platform::{self, Wake};

pub type Result<T> = std::result::Result<T, String>;

/// What a thread waits with: a pending wake it can take without blocking,
/// and a blocking wait until a wake or an absolute host-time deadline.
pub trait Wait {
    fn arm(&self);
    fn wait(&self, deadline_ns: Option<i64>) -> Wake;
}

impl Wait for platform::Waiter {
    fn arm(&self) {
        platform::Waiter::arm(self)
    }
    fn wait(&self, deadline_ns: Option<i64>) -> Wake {
        platform::Waiter::wait(self, deadline_ns)
    }
}

/// Blocks until `ready()` holds, or `now()` reaches `deadline_ns`; whether it
/// holds. A producer publishes, then wakes. Taking any pending wake before
/// the recheck means a publication the recheck misses posts its wake after
/// the arm, so the wait returns at once: no wake is lost, and many coalesce
/// into one. Every return rechecks the absolute deadline, so an early or
/// spurious wake never ends the wait.
pub fn wait_for(
    w: &impl Wait,
    deadline_ns: Option<i64>,
    now: impl Fn() -> i64,
    mut ready: impl FnMut() -> bool,
) -> bool {
    loop {
        if ready() {
            return true;
        }
        w.arm();
        if ready() {
            return true;
        }
        if deadline_ns.is_some_and(|d| now() >= d) {
            return false;
        }
        w.wait(deadline_ns);
    }
}

/// The calibration's maps at the episode's host origin: stored `origin_ns`
/// values are offsets from it (schemas §4.1), added with checked arithmetic.
pub fn activate(c: &Calibration, origin_ns: i64) -> Result<(SampleMap, SampleMap)> {
    let moved = |m: &SampleMap| -> Result<SampleMap> {
        let ns = i64::try_from(i128::from(m.origin_ns.0) + i128::from(origin_ns))
            .map_err(|_| format!("calibration {}: origin overflows", c.id))?;
        Ok(SampleMap {
            origin_ns: MonoNs(ns),
            ..*m
        })
    };
    Ok((moved(&c.capture_map)?, moved(&c.output_map)?))
}

/// Host time of a sample edge under an activated map.
pub fn edge_ns(map: &SampleMap, edge: i64) -> Result<i64> {
    map.edge_to_ns(edge)
        .map(|t| t.0)
        .map_err(|f| format!("sample edge {edge}: {f:?}"))
}

/// One capture block as the callback thread delivers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Due {
    pub seq: u64,
    pub begin: i64,
    pub frames: u32,
    /// Nominal: the map at the block's end, which no late wake rewrites.
    pub capture_ns: i64,
    /// When delivery is due: the capture instant plus any scripted delay,
    /// and never before the block ahead of it.
    pub due_ns: i64,
    /// A known gap: the block is lost and the next one reports it.
    pub lost: bool,
    pub gap_before: Gap,
}

/// The delivery schedule of `blocks`, each `(begin, frames)` in script order,
/// with the fault script's gaps and delays applied by source block sequence.
/// Nominal capture coordinates and instants stay as they were.
pub fn schedule(map: &SampleMap, blocks: &[(i64, u32)], faults: &[FaultRow]) -> Result<Vec<Due>> {
    let mut out: Vec<Due> = Vec::with_capacity(blocks.len());
    let mut lost = 0u64;
    for (seq, &(begin, frames)) in blocks.iter().enumerate() {
        let seq = seq as u64;
        let capture_ns = edge_ns(map, begin + i64::from(frames))?;
        let mut due = Due {
            seq,
            begin,
            frames,
            capture_ns,
            due_ns: capture_ns,
            lost: false,
            gap_before: if lost > 0 {
                Gap::Known(lost)
            } else {
                Gap::None
            },
        };
        for f in faults.iter().filter(|f| f.source_block_seq == seq) {
            match f.action {
                FaultAction::Gap(Gap::Known(_)) => due.lost = true,
                FaultAction::Gap(g) => {
                    return Err(format!("fault {}: {g:?} is not a known gap", f.fault_id));
                }
                FaultAction::Delay { ns } => {
                    due.due_ns = i64::try_from(i128::from(due.due_ns) + i128::from(ns))
                        .map_err(|_| format!("fault {}: delay overflows", f.fault_id))?;
                }
            }
        }
        if let Some(prev) = out.last() {
            due.due_ns = due.due_ns.max(prev.due_ns);
        }
        lost = if due.lost {
            lost + u64::from(frames)
        } else {
            0
        };
        out.push(due);
    }
    Ok(out)
}

/// The schedule's blocks due by `now`, from `next` on: a late wake delivers
/// all of them at its own instant, never as a run of on-time entries.
pub fn due_by(schedule: &[Due], next: usize, now: i64) -> std::ops::Range<usize> {
    let end = next + schedule[next..].partition_point(|d| d.due_ns <= now);
    next..end
}
