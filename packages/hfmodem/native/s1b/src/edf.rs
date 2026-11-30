// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The actual EDF dispatcher of the preparation thread (S1b design §3.2):
//! the CPU2 model's order on real time. A job is ready once its original
//! release has passed, every dependency has finished and, for capture, its
//! block has actually arrived; it re-enters the ready set after every
//! returned segment, its ready age restarting. Nothing preempts a segment.
//!
//! The equal-deadline tie-break is gate (b)'s open question, so it is
//! selectable, as in the model: by original release (the verdict's) or first
//! in, first out by latest move to ready.
use std::{cmp::Reverse, collections::BinaryHeap};

use hfmodem_engine::boundary::RequestId;
use hfmodem_s1::model::{self, JobKind, Order, TieBreak};

/// The model's kinds in its table order, then the two ready-set jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Engine(JobKind),
    ReadySetBuild,
    ReadySetPublish,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Engine(k) => k.name(),
            Self::ReadySetBuild => "ready_set_build",
            Self::ReadySetPublish => "ready_set_publish",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub kind: Kind,
    /// The original release; `None` releases the job when its dependencies finish.
    pub release: Option<i64>,
    pub deadline: i64,
    pub deps: Vec<usize>,
    pub request: Option<RequestId>,
    /// Released only once [`Edf::arrived`] says its input has actually arrived.
    pub arrival: bool,
    /// Dependencies met by a returned segment rather than a finished job, a
    /// control interleaving's (§3.2), each signalled by [`Edf::met`].
    pub early: usize,
}

/// Why a job became ready: the latest of the instants it waited for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    Release,
    Support,
    Dependency,
    Yield,
}

/// By `Cause as usize`.
pub const CAUSES: [Cause; 4] = [
    Cause::Release,
    Cause::Support,
    Cause::Dependency,
    Cause::Yield,
];

impl Cause {
    pub fn name(self) -> &'static str {
        match self {
            Self::Release => "release",
            Self::Support => "support",
            Self::Dependency => "dependency",
            Self::Yield => "yield",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispatch {
    pub job: usize,
    pub ready_since: i64,
    pub cause: Cause,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Waiting,
    Ready,
    Running,
    /// Off the ready set between segments until [`Edf::resume`].
    Parked,
    Done,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EdfError {
    BadReference(usize),
    /// A transition the job's state forbids.
    State {
        job: usize,
        state: State,
    },
}

pub struct Edf {
    specs: Vec<Spec>,
    tie: TieBreak,
    dependents: Vec<Vec<usize>>,
    deps_left: Vec<usize>,
    deps_done: Vec<i64>,
    arrived: Vec<Option<i64>>,
    release: Vec<Option<i64>>,
    state: Vec<State>,
    ready_since: Vec<i64>,
    cause: Vec<Cause>,
    pending: BinaryHeap<Reverse<(i64, usize)>>,
    ready: BinaryHeap<Reverse<Order<Kind>>>,
    done: usize,
}

impl Edf {
    pub fn new(specs: Vec<Spec>, tie: TieBreak) -> Result<Self, EdfError> {
        let n = specs.len();
        let mut dependents = vec![Vec::new(); n];
        let mut deps_left = vec![0; n];
        for (j, s) in specs.iter().enumerate() {
            let mut deps = s.deps.clone();
            deps.sort_unstable();
            deps.dedup();
            for &d in &deps {
                if d >= n || d == j {
                    return Err(EdfError::BadReference(j));
                }
                dependents[d].push(j);
            }
            deps_left[j] = deps.len() + s.early;
        }
        let mut e = Self {
            release: specs.iter().map(|s| s.release).collect(),
            tie,
            dependents,
            deps_left,
            deps_done: vec![i64::MIN; n],
            arrived: vec![None; n],
            state: vec![State::Waiting; n],
            ready_since: vec![0; n],
            cause: vec![Cause::Release; n],
            pending: BinaryHeap::new(),
            ready: BinaryHeap::new(),
            done: 0,
            specs,
        };
        for j in 0..n {
            e.consider(j);
        }
        Ok(e)
    }

    pub fn len(&self) -> usize {
        self.specs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    pub fn spec(&self, j: usize) -> &Spec {
        &self.specs[j]
    }

    pub fn state(&self, j: usize) -> State {
        self.state[j]
    }

    pub fn all_done(&self) -> bool {
        self.done == self.specs.len()
    }

    /// A waiting job whose dependencies are done and whose input is in goes
    /// to the release queue at the later of its release and that instant.
    fn consider(&mut self, j: usize) {
        if self.state[j] != State::Waiting || self.deps_left[j] > 0 {
            return;
        }
        let arrived = match (self.specs[j].arrival, self.arrived[j]) {
            (true, None) => return,
            (_, a) => a.unwrap_or(i64::MIN),
        };
        let Some(release) = self.release[j] else {
            return;
        };
        let at = release.max(self.deps_done[j]).max(arrived);
        // A job its dependencies release has no release of its own to wait for.
        self.cause[j] = if self.specs[j].release.is_none() {
            Cause::Dependency
        } else if at == release {
            Cause::Release
        } else if at == arrived {
            Cause::Support
        } else {
            Cause::Dependency
        };
        self.ready_since[j] = at;
        self.pending.push(Reverse((at, j)));
    }

    fn key(&self, j: usize) -> Order<Kind> {
        let s = &self.specs[j];
        model::order(
            s.deadline,
            self.release[j].unwrap(),
            self.ready_since[j],
            s.kind,
            s.request,
            j,
            self.tie,
        )
    }

    /// The input of an arrival job is in, at `at`.
    pub fn arrived(&mut self, j: usize, at: i64) {
        if self.arrived[j].is_none() {
            self.arrived[j] = Some(at);
            self.consider(j);
        }
    }

    /// When the next job not yet ready becomes ready, if one is queued.
    pub fn next_release(&self) -> Option<i64> {
        self.pending.peek().map(|Reverse((at, _))| *at)
    }

    /// The earliest-deadline ready job at `now`, which is now running.
    pub fn pop(&mut self, now: i64) -> Option<Dispatch> {
        while let Some(&Reverse((at, j))) = self.pending.peek() {
            if at > now {
                break;
            }
            self.pending.pop();
            self.state[j] = State::Ready;
            self.ready.push(Reverse(self.key(j)));
        }
        let Reverse(k) = self.ready.pop()?;
        let j = k.4;
        self.state[j] = State::Running;
        Some(Dispatch {
            job: j,
            ready_since: self.ready_since[j],
            cause: self.cause[j],
        })
    }

    fn running(&self, j: usize) -> Result<(), EdfError> {
        match self.state[j] {
            State::Running => Ok(()),
            state => Err(EdfError::State { job: j, state }),
        }
    }

    /// A segment of `j` returned at `at` with work left: back to the ready set.
    pub fn yielded(&mut self, j: usize, at: i64) -> Result<(), EdfError> {
        self.running(j)?;
        self.ready_since[j] = at;
        self.cause[j] = Cause::Yield;
        self.state[j] = State::Ready;
        self.ready.push(Reverse(self.key(j)));
        Ok(())
    }

    /// A segment returned, but the job may not run again until [`Edf::resume`].
    pub fn park(&mut self, j: usize) -> Result<(), EdfError> {
        self.running(j)?;
        self.state[j] = State::Parked;
        Ok(())
    }

    pub fn resume(&mut self, j: usize, at: i64) -> Result<(), EdfError> {
        match self.state[j] {
            State::Parked => {
                self.state[j] = State::Running;
                self.yielded(j, at)
            }
            state => Err(EdfError::State { job: j, state }),
        }
    }

    /// Ends `j` at `at`, whether its last segment ran or it was ended between
    /// segments (a parked read a reset destroyed).
    pub fn complete(&mut self, j: usize, at: i64) -> Result<(), EdfError> {
        match self.state[j] {
            State::Running | State::Parked => {}
            state => return Err(EdfError::State { job: j, state }),
        }
        self.state[j] = State::Done;
        self.done += 1;
        for i in 0..self.dependents[j].len() {
            self.met(self.dependents[j][i], at);
        }
        Ok(())
    }

    fn satisfy(&mut self, d: usize, at: i64) {
        self.deps_left[d] -= 1;
        self.deps_done[d] = self.deps_done[d].max(at);
        self.consider(d);
    }

    /// One dependency of `d` is met at `at`: a finished job, or a returned
    /// segment that one of its early dependencies waits for.
    pub fn met(&mut self, d: usize, at: i64) {
        self.satisfy(d, at);
        if self.release[d].is_none() && self.deps_left[d] == 0 {
            self.release[d] = Some(at);
            self.consider(d);
        }
    }
}
