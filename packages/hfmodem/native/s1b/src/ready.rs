// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Ready sets and their publication (S1b design §3.2, schemas §3.2).
//!
//! Both ready-set jobs step as reads do: every step runs exactly k units but
//! the one that ends the job, so a bound of ⌈units ÷ k⌉ k-steps covers them
//! by the same rule (`fixture::s1b::steps`). Their units are structural: a
//! build runs one per row and one to seal, a publication one to claim its
//! slot, one per row and one to publish, at most `PLAN_ROWS_MAX + 2`. Neither
//! touches an FFT, so between reads the worker's thread-local plans stay as
//! the last read left them.
use std::{
    collections::BTreeMap,
    num::NonZeroU32,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
};

use arrayvec::ArrayVec;
use hfmodem_engine::boundary::{
    Digest, OpportunityId, OutputsRef, PLAN_ROWS_MAX, PlanRow, RequestId, RxStatus,
};
use hfmodem_s1::bounds::Remaining;
pub use hfmodem_s1::fixture::s1b::{BUILD_UNITS_MAX, PUBLISH_UNITS_MAX, READY_SET_K};

use crate::{
    channel::{Record, Sender, halves, whole},
    plan::SetPlan,
    platform::{self, Waker},
};

/// Runs `unit` until it ends the job or has run `k` times; the units run and
/// whether the job ended.
pub fn step(k: NonZeroU32, mut unit: impl FnMut() -> bool) -> (u32, bool) {
    for n in 1..=k.get() {
        if unit() {
            return (n, true);
        }
    }
    (k.get(), false)
}

/// Schemas §3.2's `EligibilityReason`, in the order a fact reports the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Reason {
    Eligible,
    IncompleteSupport,
    Cancelled,
    StaleConnect,
    StaleEpoch,
    Gap,
    UnqualifiedCapture,
    FutureStamp,
    MissingBound,
    InsufficientStartBudget,
    LateCompletion,
    MissingPublicationWitness,
    PublicationMismatch,
    LatePublication,
    ControlNotApplied,
    DecisionMismatch,
}

const REASONS: [Reason; 16] = [
    Reason::Eligible,
    Reason::IncompleteSupport,
    Reason::Cancelled,
    Reason::StaleConnect,
    Reason::StaleEpoch,
    Reason::Gap,
    Reason::UnqualifiedCapture,
    Reason::FutureStamp,
    Reason::MissingBound,
    Reason::InsufficientStartBudget,
    Reason::LateCompletion,
    Reason::MissingPublicationWitness,
    Reason::PublicationMismatch,
    Reason::LatePublication,
    Reason::ControlNotApplied,
    Reason::DecisionMismatch,
];

impl Reason {
    pub fn name(self) -> &'static str {
        [
            "eligible",
            "incomplete_support",
            "cancelled",
            "stale_connect",
            "stale_epoch",
            "gap",
            "unqualified_capture",
            "future_stamp",
            "missing_bound",
            "insufficient_start_budget",
            "late_completion",
            "missing_publication_witness",
            "publication_mismatch",
            "late_publication",
            "control_not_applied",
            "decision_mismatch",
        ][self as usize]
    }
}

/// What the preparation thread holds of a finished read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadFacts {
    pub id: RequestId,
    pub status: RxStatus,
    pub decision: Digest,
    pub outputs: OutputsRef,
    pub start_ns: i64,
    pub end_ns: i64,
    /// The bound at the read's start.
    pub start: Remaining,
    /// Any resume or the finish found the read past its bound.
    pub overrun: bool,
    /// Its support meets a lost block.
    pub gap: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fact {
    pub request: RequestId,
    pub decision: Digest,
    pub outputs: OutputsRef,
    pub process_end_ns: i64,
    pub reason: Reason,
}

impl Fact {
    pub fn eligible(&self) -> bool {
        self.reason == Reason::Eligible
    }
}

/// The fact for `row` with T at `t_ns`, from its read and the connect
/// generation now current. Capture quality and stamps are the probes' (B9);
/// the publication reasons are the selector's (B8).
pub fn fact(row: &PlanRow, t_ns: i64, read: &ReadFacts, connect_gen: u32) -> Fact {
    let budget = |r: &ReadFacts| match r.start {
        Remaining::Missing => Some(Reason::MissingBound),
        Remaining::Overrun => Some(Reason::InsufficientStartBudget),
        Remaining::Bounded {
            cpu_ns,
            dispatch_ns,
        } => {
            let need = i128::from(r.start_ns) + i128::from(cpu_ns) + i128::from(dispatch_ns);
            (r.overrun || need > i128::from(t_ns)).then_some(Reason::InsufficientStartBudget)
        }
    };
    let reason = match read.status {
        RxStatus::Incomplete { .. } => Reason::IncompleteSupport,
        RxStatus::Cancelled => Reason::Cancelled,
        _ if read.id.connect_gen() != connect_gen => Reason::StaleConnect,
        RxStatus::Stale => Reason::StaleEpoch,
        _ if read.gap => Reason::Gap,
        _ => budget(read)
            .or((read.end_ns > t_ns).then_some(Reason::LateCompletion))
            .or((read.decision != row.required_decision).then_some(Reason::DecisionMismatch))
            .unwrap_or(Reason::Eligible),
    };
    Fact {
        request: read.id,
        decision: read.decision,
        outputs: read.outputs,
        process_end_ns: read.end_ns,
        reason,
    }
}

/// The fact for a read a reset destroyed mid-read at `at`: it has no verdict
/// and names no output, and its connect generation is gone.
pub fn destroyed(id: RequestId, at: i64) -> Fact {
    Fact {
        request: id,
        decision: Digest([0; 32]),
        outputs: OutputsRef {
            slot: u32::MAX,
            generation: 0,
        },
        process_end_ns: at,
        reason: Reason::StaleConnect,
    }
}

/// What a build reads its facts from, borrowed for its step.
pub struct Reads<'a> {
    pub facts: &'a BTreeMap<RequestId, ReadFacts>,
    /// Reads a reset destroyed mid-read, and when.
    pub destroyed: &'a BTreeMap<RequestId, i64>,
    pub connect_gen: u32,
}

/// A build in flight: one unit per row's fact, then one to seal. It borrows
/// what it reads and moves its facts into the set it seals, so a step's
/// work is its units' and nothing besides (S1b design §8).
#[derive(Debug, Default)]
pub struct Build {
    next: usize,
    facts: ArrayVec<Fact, PLAN_ROWS_MAX>,
}

impl Build {
    /// One unit: `Ok(true)` once sealed into `built`. A row whose read has
    /// neither a verdict nor a destruction is that read's id.
    pub fn unit(
        &mut self,
        set: &SetPlan,
        reads: &Reads,
        built: &mut Option<ReadySet>,
    ) -> Result<bool, RequestId> {
        let Some(row) = set.rows.get(self.next) else {
            *built = Some(ReadySet {
                opportunity: set.opportunity,
                path_id: set.path_id,
                through_control_seq: set.through_control_seq,
                facts: std::mem::take(&mut self.facts),
            });
            return Ok(true);
        };
        let id = row.required_request;
        let f = match (reads.facts.get(&id), reads.destroyed.get(&id)) {
            (Some(read), _) => fact(row, set.t_ns[self.next], read, reads.connect_gen),
            (None, Some(&at)) => destroyed(id, at),
            (None, None) => return Err(id),
        };
        self.facts.push(f);
        self.next += 1;
        Ok(false)
    }
}

/// Where a publication goes and whom it tells.
pub struct Signal<'a> {
    pub ring: &'a SetRing,
    pub witness: &'a mut Sender<Witness>,
    pub selector: Option<&'a Waker>,
    /// Publications so far, the next witness's sequence number.
    pub publications: &'a mut u64,
}

/// The slot a publication found none of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Ring,
    Witness,
}

impl Refused {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ring => "ring",
            Self::Witness => "witness",
        }
    }
}

/// A publication in flight: one unit to claim its slot, one per row, and
/// one for the release store, the stamp after it, the witness and the
/// wake, all inside the step that ends it.
#[derive(Debug, Default)]
pub struct Publish {
    slot: Option<u32>,
    next: usize,
}

impl Publish {
    /// One unit: `true` once the job ends, published or refused.
    pub fn unit(&mut self, set: &ReadySet, s: &mut Signal, refused: &mut Option<Refused>) -> bool {
        match self.slot {
            None => match s.ring.claim() {
                Some(x) => {
                    s.ring.write_header(x, set);
                    self.slot = Some(x);
                    false
                }
                None => {
                    *refused = Some(Refused::Ring);
                    true
                }
            },
            Some(x) if self.next < set.facts.len() => {
                s.ring.write_fact(x, self.next, &set.facts[self.next]);
                self.next += 1;
                false
            }
            Some(x) => {
                let handle = s.ring.publish(x);
                // After the release store, never before: an upper bound on
                // publication (§3.2).
                let w = Witness {
                    set: handle,
                    publication_seq: *s.publications,
                    published_by: platform::clock_after_stores(),
                };
                // Published before signalled (§3.1).
                match s.witness.send(&w) {
                    Ok(_) => {
                        *s.publications += 1;
                        if let Some(sel) = s.selector {
                            sel.wake();
                        }
                    }
                    Err(_) => *refused = Some(Refused::Witness),
                }
                true
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadySet {
    pub opportunity: OpportunityId,
    pub path_id: u32,
    pub through_control_seq: u64,
    pub facts: ArrayVec<Fact, PLAN_ROWS_MAX>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handle {
    pub slot: u32,
    pub generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Witness {
    pub set: Handle,
    pub publication_seq: u64,
    pub published_by: i64,
}

impl Record for Witness {
    const WORDS: usize = 6;

    fn encode(&self, out: &mut [u32]) {
        out[0] = self.set.slot;
        out[1] = self.set.generation;
        out[2..4].copy_from_slice(&halves(self.publication_seq));
        out[4..6].copy_from_slice(&halves(self.published_by as u64));
    }

    fn decode(w: &[u32]) -> Self {
        Self {
            set: Handle {
                slot: w[0],
                generation: w[1],
            },
            publication_seq: whole(w[2], w[3]),
            published_by: whole(w[4], w[5]) as i64,
        }
    }
}

const HEADER_WORDS: usize = 12;
const FACT_WORDS: usize = 15;
const SET_WORDS: usize = HEADER_WORDS + PLAN_ROWS_MAX * FACT_WORDS;

fn header(set: &ReadySet, out: &mut [u32; HEADER_WORDS]) {
    let o = &set.opportunity;
    let s = o.session_id;
    for (i, w) in out[..4].iter_mut().enumerate() {
        *w = (s >> (32 * i)) as u32;
    }
    out[4] = o.grid_epoch;
    out[5..7].copy_from_slice(&halves(o.raster_index as u64));
    out[7] = u32::from(o.subslot) | u32::from(o.direction) << 8;
    out[8] = set.path_id;
    out[9..11].copy_from_slice(&halves(set.through_control_seq));
    out[11] = set.facts.len() as u32;
}

fn encode_fact(f: &Fact, out: &mut [u32; FACT_WORDS]) {
    out[0] = f.request.connect_gen();
    out[1] = f.request.ordinal();
    for (i, c) in f.decision.0.chunks_exact(4).enumerate() {
        out[2 + i] = u32::from_le_bytes(c.try_into().unwrap());
    }
    out[10] = f.outputs.slot;
    out[11] = f.outputs.generation;
    out[12..14].copy_from_slice(&halves(f.process_end_ns as u64));
    out[14] = f.reason as u32;
}

fn decode_fact(w: &[u32]) -> Fact {
    let mut d = [0u8; 32];
    for (i, c) in d.chunks_exact_mut(4).enumerate() {
        c.copy_from_slice(&w[2 + i].to_le_bytes());
    }
    Fact {
        request: RequestId::new(w[0], w[1]),
        decision: Digest(d),
        outputs: OutputsRef {
            slot: w[10],
            generation: w[11],
        },
        process_end_ns: whole(w[12], w[13]) as i64,
        reason: REASONS[w[14] as usize],
    }
}

/// The bounded ring of published sets. The preparation thread owns a slot
/// from its claim until it publishes; the selector owns it from the witness
/// until it acknowledges, after which the slot may be claimed again. A
/// publication linearizes at its slot's generation release store.
pub struct SetRing {
    cells: Box<[AtomicU32]>,
    generations: Box<[AtomicU32]>,
    free: Box<[AtomicBool]>,
}

impl SetRing {
    pub fn new(slots: u32) -> Arc<Self> {
        let n = slots as usize;
        Arc::new(Self {
            cells: (0..n * SET_WORDS).map(|_| AtomicU32::new(0)).collect(),
            generations: (0..n).map(|_| AtomicU32::new(0)).collect(),
            free: (0..n).map(|_| AtomicBool::new(true)).collect(),
        })
    }

    pub fn slots(&self) -> u32 {
        self.generations.len() as u32
    }

    fn cells(&self, slot: u32) -> &[AtomicU32] {
        let i = slot as usize * SET_WORDS;
        &self.cells[i..i + SET_WORDS]
    }

    /// A free slot, now the caller's; `None` when every slot awaits its
    /// acknowledgment: Capacity, never an overwrite.
    pub fn claim(&self) -> Option<u32> {
        let slot = self.free.iter().position(|f| f.load(Ordering::Acquire))?;
        self.free[slot].store(false, Ordering::Relaxed);
        Some(slot as u32)
    }

    fn write(&self, slot: u32, at: usize, words: &[u32]) {
        for (c, w) in self.cells(slot)[at..].iter().zip(words) {
            c.store(*w, Ordering::Relaxed);
        }
    }

    pub fn write_header(&self, slot: u32, set: &ReadySet) {
        let mut w = [0; HEADER_WORDS];
        header(set, &mut w);
        self.write(slot, 0, &w);
    }

    pub fn write_fact(&self, slot: u32, row: usize, f: &Fact) {
        let mut w = [0; FACT_WORDS];
        encode_fact(f, &mut w);
        self.write(slot, HEADER_WORDS + row * FACT_WORDS, &w);
    }

    /// The release store that publishes the slot's contents.
    pub fn publish(&self, slot: u32) -> Handle {
        let g = &self.generations[slot as usize];
        let generation = g.load(Ordering::Relaxed).wrapping_add(1);
        g.store(generation, Ordering::Release);
        Handle { slot, generation }
    }

    /// The set a witness names, or `None` if the slot's generation differs.
    pub fn read(&self, h: Handle) -> Option<ReadySet> {
        let g = self.generations.get(h.slot as usize)?;
        if g.load(Ordering::Acquire) != h.generation {
            return None;
        }
        let cells = self.cells(h.slot);
        let at = |i: usize| cells[i].load(Ordering::Relaxed);
        let session = (0..4).fold(0u128, |s, i| s | u128::from(at(i)) << (32 * i));
        let mut facts = ArrayVec::new();
        for row in 0..(at(11) as usize).min(PLAN_ROWS_MAX) {
            let base = HEADER_WORDS + row * FACT_WORDS;
            let mut f = [0u32; FACT_WORDS];
            for (i, x) in f.iter_mut().enumerate() {
                *x = at(base + i);
            }
            facts.push(decode_fact(&f));
        }
        Some(ReadySet {
            opportunity: OpportunityId {
                session_id: session,
                grid_epoch: at(4),
                raster_index: whole(at(5), at(6)) as i64,
                subslot: at(7) as u8,
                direction: (at(7) >> 8) as u8,
            },
            path_id: at(8),
            through_control_seq: whole(at(9), at(10)),
            facts,
        })
    }

    /// The selector is done with the slot.
    pub fn acknowledge(&self, slot: u32) {
        self.free[slot as usize].store(true, Ordering::Release);
    }

    /// Whether the slot awaits a claim: acknowledged, or never claimed.
    pub fn is_free(&self, slot: u32) -> bool {
        self.free[slot as usize].load(Ordering::Acquire)
    }
}
