// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The callback thread (S1b design §3.1, CPU3): timed capture delivery, and
//! the drain of ready-set witnesses that selection at S will consume (B8).
//! It waits only on absolute deadlines and wakes, never allocates and never
//! blocks on a full channel: a refused record is counted.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::{
    channel::{Receiver, Sender},
    pace::{self, Due},
    platform::{self, Waiter, Waker},
    ready::{ReadySet, SetRing, Witness},
    trace::{Tag, Trace},
    worker::Block,
};

pub struct Callback<'a> {
    pub schedule: &'a [Due],
    pub waiter: &'a Waiter,
    pub worker: &'a Waker,
    pub capture: &'a mut Sender<Block>,
    pub witness: &'a mut Receiver<Witness>,
    pub ring: &'a SetRing,
    pub trace: &'a mut Sender<Trace>,
    /// Set once the worker is done: nothing more will be published.
    pub stop: &'a AtomicBool,
    /// Shared with the worker, which ends the episode on the first refusal.
    pub refused: &'a AtomicU64,
    /// Set just before each wait and cleared after it: the bootstrap's
    /// trials wake this thread only once it is waiting (S1b design §8).
    pub parked: &'a AtomicBool,
}

/// A witness as drained: when, and the set it named, if its generation held.
pub type Drained = (Witness, i64, Option<ReadySet>);

#[derive(Debug, Default)]
pub struct CallbackReport {
    pub delivered: u64,
    /// Deliveries the capture channel refused.
    pub refused: u64,
    /// Wakes that found more than one block due, and the most found at once.
    pub late_batches: u64,
    pub most_at_once: usize,
    pub sets: Vec<Drained>,
    /// Witnesses past the record's preallocated capacity, acknowledged unrecorded.
    pub witnesses_dropped: u64,
    /// Trace records this thread's full trace channel refused.
    pub trace_dropped: u64,
}

impl Callback<'_> {
    /// `sets` is preallocated, so recording a witness never allocates.
    pub fn run(self, mut sets: Vec<Drained>) -> CallbackReport {
        let mut report = CallbackReport::default();
        let mut next = 0;
        loop {
            let now = platform::now_ns();
            let due = pace::due_by(self.schedule, next, now);
            if due.len() > 1 {
                report.late_batches += 1;
            }
            report.most_at_once = report.most_at_once.max(due.len());
            let any = !due.is_empty();
            for i in due {
                let d = &self.schedule[i];
                // Logged at the actual wake; the nominal instant stays the map's.
                let publish_ns = platform::now_ns();
                let block = Block {
                    seq: d.seq,
                    entry_ns: now,
                    publish_ns,
                };
                match self.capture.send(&block) {
                    Ok(_) => report.delivered += 1,
                    Err(_) => {
                        report.refused += 1;
                        self.refused.fetch_add(1, Ordering::Release);
                    }
                }
                let _ = self.trace.send(&Trace {
                    tag: Tag::Arrival,
                    job: d.seq as u32,
                    a: d.due_ns,
                    b: now,
                    c: publish_ns as u64,
                    d: u64::from(d.lost),
                });
                next = i + 1;
            }
            if any {
                self.worker.wake();
            }
            while let Some(w) = self.witness.recv() {
                let at = platform::now_ns();
                let set = self.ring.read(w.set);
                self.ring.acknowledge(w.set.slot);
                let _ = self.trace.send(&Trace {
                    tag: Tag::Witness,
                    job: w.publication_seq as u32,
                    a: w.published_by,
                    b: at,
                    c: u64::from(w.set.slot),
                    d: u64::from(w.set.generation),
                });
                if sets.len() < sets.capacity() {
                    sets.push((w, at, set));
                } else {
                    report.witnesses_dropped += 1;
                }
            }
            // The worker ends only after ingesting every block, or on a fault,
            // when nothing more is owed either way.
            if self.stop.load(Ordering::Acquire) && self.witness.is_empty() {
                break;
            }
            let deadline = self.schedule.get(next).map(|d| d.due_ns);
            let (witness, stop) = (&*self.witness, self.stop);
            self.parked.store(true, Ordering::Release);
            pace::wait_for(self.waiter, deadline, platform::now_ns, || {
                !witness.is_empty() || stop.load(Ordering::Acquire)
            });
            self.parked.store(false, Ordering::Release);
        }
        report.sets = sets;
        report.trace_dropped = self.trace.refused();
        report
    }
}
