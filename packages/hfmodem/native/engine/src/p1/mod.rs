// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! `PreparedRx` over the landed P1 kernels, reading from one history ring and
//! the continuous shared banks (S1 design §3.3), each read run by one owned
//! driver that steps can pause at any checkpoint (S1b design §2.1).

mod banks;
mod history;
mod serve;
#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::collections::VecDeque;
use std::future::Future;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

use arrayvec::ArrayVec;

use crate::boundary::{
    ArithmeticFault, CandidateKey, CaptureBlock, Digest, Disposition, DispositionKind, Epochs,
    IngestReceipt, OutputsRef, P1State, PacketMemory, PreparedRx, RequestId, RxFault, RxKind,
    RxOutputs, RxRequest, RxStatus, RxVerdict, SampleRange, SeqFault, Sequence, Snapshot,
    StepOutcome, TRIAL_ROWS_MAX, TrialRow, TrialSelection, TrialSummary, WorkCounters,
};
use crate::receive::coordinates::Span;
use crate::receive::{identity, p1_tones, trials, work};
use banks::{HannArena, HannWork, StreamTones, ToneScratch};
use history::{History, SEGMENT};

pub use crate::receive::p1_tones::Arithmetic;

/// Where the 1400/1600 Hz bank starts: at each request's zero, as N4026
/// (`p1-f32-*-h64-v2`), or once for the stream (`p1-f32-*-h64-stream-v1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tones {
    Request,
    Stream,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// The fixture's workload bound; rounded up to 4096.
    pub history_samples: u32,
    pub hann_cache_blocks: u32,
    /// Requests queued or undisposed, and outputs queued or unreleased.
    pub slots: u32,
    pub arithmetic: Arithmetic,
    pub tones: Tones,
    /// The stream's first sample.
    pub start: i64,
    pub connect_gen: u32,
    /// Each request rebuilds its stream tone segments and Hann blocks from its
    /// support, as N4026's session path did: the same numbers as the shared
    /// banks, without their continuity (S1 design §5.1 rebuilt mode).
    pub rebuild: bool,
    /// Packet reads record their trial rows (design §4.2) for comparison,
    /// reading each pass to its end as the reference enumerates it. Off in
    /// production, which stops at the first packet.
    pub trials: bool,
    /// Driver polls one `step` makes before it yields; `None` runs each read
    /// to its verdict.
    pub unit_policy: Option<UnitPolicy>,
}

/// The driver polls one `step` groups for each kind of read (S1b design
/// §2.3). Each k is fixed and host-independent: a host admits the policy only
/// if its unit inventory shows k of the kind's largest polls, with dispatch,
/// within 2 ms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitPolicy {
    pub id: &'static str,
    /// Indexed by `RxKind as usize`.
    pub k: [NonZeroU32; RxKind::ALL.len()],
}

impl UnitPolicy {
    /// Every poll a step of its own: the unit-bound proof and a diagnostic.
    pub const ONE_POLL: Self = Self::uniform("one-poll-v1", NonZeroU32::MIN);

    pub const fn uniform(id: &'static str, k: NonZeroU32) -> Self {
        Self {
            id,
            k: [k; RxKind::ALL.len()],
        }
    }

    /// Derived from warm repeats only, which hid cold FFT-plan and
    /// first-touch costs; kept so its receipts still name it.
    pub const FIXED_KIND_K_V1: Self = Self::per_kind("fixed-kind-k-v1", [7, 16, 6, 25, 42, 70, 56]);

    /// Admitted by the development unit inventory in `s1/tests/fixtures/units/`,
    /// whose README derives each k from cold and warm runs.
    pub const FIXED_KIND_K_V2: Self = Self::per_kind("fixed-kind-k-v2", [7, 16, 5, 25, 42, 41, 35]);

    /// The fixed per-kind policies the current unit inventory measures (§2.3).
    pub const FIXED: [Self; 1] = [Self::FIXED_KIND_K_V2];

    /// `k` in `RxKind::ALL` order.
    const fn per_kind(id: &'static str, k: [u32; RxKind::ALL.len()]) -> Self {
        let mut polls = [NonZeroU32::MIN; RxKind::ALL.len()];
        let mut i = 0;
        while i < polls.len() {
            polls[i] = NonZeroU32::new(k[i]).unwrap();
            i += 1;
        }
        Self { id, k: polls }
    }

    pub fn named(id: &str) -> Option<Self> {
        [Self::ONE_POLL, Self::FIXED_KIND_K_V1]
            .into_iter()
            .chain(Self::FIXED)
            .find(|p| p.id == id)
    }

    pub fn k(&self, kind: RxKind) -> NonZeroU32 {
        self.k[kind as usize]
    }
}

impl Config {
    pub const HANN_CACHE_BLOCKS: u32 = 4096;

    pub fn identity(&self) -> &'static str {
        match (self.tones, self.arithmetic) {
            (Tones::Request, Arithmetic::Scalar) => identity::V2_SCALAR,
            (Tones::Request, Arithmetic::Neon) => identity::V2_NEON,
            (Tones::Stream, Arithmetic::Scalar) => identity::STREAM_SCALAR,
            (Tones::Stream, Arithmetic::Neon) => identity::STREAM_NEON,
        }
    }
}

/// A verdict's digests depend on the fixture's comparator registry, so the
/// harness supplies them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Digests {
    pub decision: Digest,
    pub bits: Digest,
    pub trials: Digest,
}

pub trait OutputDigests {
    /// `None` for a verdict without outputs; `trials` in the reference's
    /// order. A read's last polls run it, so it takes a checkpoint after each
    /// 4096 bytes it digests (S1b design §2.3).
    fn digests(
        &mut self,
        outputs: Option<&RxOutputs>,
        trials: TrialRows,
    ) -> impl Future<Output = Digests>;
}

/// The trial rows a read recorded, which its thread holds only while one of
/// its polls runs: each look is one synchronous call that ends before any
/// checkpoint.
pub struct TrialRows(());

impl TrialRows {
    /// The rows lent to the poll in progress: none outside a read's poll.
    pub fn lent() -> Self {
        Self(())
    }

    pub fn len(&self) -> usize {
        trials::len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn read<T>(&self, range: std::ops::Range<usize>, f: impl FnOnce(&[TrialRow]) -> T) -> T {
        trials::rows(|rows| f(&rows[range]))
    }
}

/// Samples, rows or observations one poll copies, converts or scans.
const CHUNK: usize = 128;

/// Measured bytes of each bounded store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Storage {
    pub history: usize,
    pub tones: usize,
    pub side: usize,
    /// The private core a read rebuilds its side segments and refills with.
    pub read_core: usize,
    pub hann: usize,
    /// The arena's key index, FIFO order, keys, evicted set and block `Rc` headers.
    pub hann_index: usize,
    /// Trial rows, held only while recording.
    pub trials: usize,
    /// The vectors reads lease, all free while no read runs.
    pub pool: usize,
    /// The packet-memory version stores, the live one included.
    pub versions: usize,
    /// The driver future, whose frame every read's state lives in.
    pub driver: usize,
}

/// A commit's semantic effect, applied only if memory has not moved since.
struct Proposal {
    base_version: u64,
    memory: PacketMemory,
}

struct Queued {
    req: RxRequest,
    valid: SampleRange,
    slot: u32,
}

struct Undisposed {
    id: RequestId,
    proposal: Option<Proposal>,
}

enum Held {
    Free,
    Reserved,
    Published(RxOutputs),
}

struct Slot {
    generation: u32,
    held: Held,
}

/// The worker-local stores the receiver and its driver share. Each borrow
/// ends inside one synchronous call, before any checkpoint.
struct Stores {
    history: RefCell<History>,
    tones: Option<RefCell<StreamTones>>,
    hann: HannArena,
}

/// What the receiver hands its driver to start the head read.
struct Activation {
    q: Queued,
    status: RxStatus,
    support_epochs: Epochs,
    outputs: OutputsRef,
    /// Memory as the read began: its proposal is against this version.
    state: Rc<P1State>,
    floor: i64,
    counters: WorkCounters,
    generation: u64,
}

enum Command {
    Read(Activation),
    /// Drop the read in flight at its checkpoint, unpolled.
    Abort,
}

/// The read's end. Each verdict's seq is issued on delivery.
enum Event {
    Done {
        verdict: RxVerdict,
        outputs: Option<RxOutputs>,
        proposal: Option<Proposal>,
    },
    Aborted(RxVerdict),
    Fault(RxFault),
}

#[derive(Default)]
struct Mailbox {
    command: Option<Command>,
    event: Option<Event>,
}

/// The read in flight, or a cancelled one whose verdict the next step delivers.
struct Active {
    id: RequestId,
    kind: RxKind,
    /// Driver polls made for the read, the abort's included.
    polls: u64,
    valid: SampleRange,
    slot: u32,
    poll: work::PollState,
    rows: Option<Vec<TrialRow>>,
    cancelled: Option<RxVerdict>,
}

pub struct P1Rx {
    config: Config,
    stores: Rc<Stores>,
    /// Bytes of the driver's side segments and read core, fixed at construction.
    scratch: (usize, usize),
    mailbox: Rc<RefCell<Mailbox>>,
    /// The one driver, built with the receiver and polled only by it.
    driver: Pin<Box<dyn Future<Output = ()>>>,
    /// The vectors reads lease, lent to each poll of the driver.
    pool: Option<work::Pool>,
    active: Option<Active>,
    queue: VecDeque<Queued>,
    undisposed: VecDeque<Undisposed>,
    slots: Vec<Slot>,
    state: Rc<P1State>,
    /// Version stores for a commit, clear or restore while a read's snapshot
    /// holds the live one, and those retired until no read does.
    spare: Vec<Rc<P1State>>,
    retired: Vec<Rc<P1State>>,
    connect_gen: u32,
    ordinals: Sequence,
    verdicts: Sequence,
    dispositions: Sequence,
    drained: VecDeque<Disposition>,
    /// Trial rows while no read holds them.
    trials: Vec<TrialRow>,
    totals: WorkCounters,
    high_water: u64,
}

fn span(r: SampleRange) -> Span {
    Span::new(r.begin(), r.len() as usize).unwrap()
}

fn intersect(a: SampleRange, b: SampleRange) -> SampleRange {
    let begin = a.begin().max(b.begin());
    SampleRange::new(begin, a.end().min(b.end()).max(begin)).unwrap()
}

/// Polls a synchronous call's kernel to completion under its own thread
/// state, counting its units. Never inside a read's poll.
fn run<F: Future>(future: F) -> (F::Output, u64) {
    work::assert_not_resumable("run");
    let mut state = work::PollState::default();
    let _poll = work::PollScope::enter(&mut state);
    let mut future = std::pin::pin!(future);
    let mut ctx = Context::from_waker(Waker::noop());
    let mut units = 0;
    loop {
        units += 1;
        let poll = future.as_mut().poll(&mut ctx);
        work::unit_done();
        if let Poll::Ready(value) = poll {
            return (value, units);
        }
    }
}

/// Polls `read` once per driver poll until it ends or an abort is posted;
/// an aborted read is dropped unpolled.
async fn abortable<F: Future>(read: F, mailbox: &RefCell<Mailbox>) -> Option<F::Output> {
    let mut read = std::pin::pin!(read);
    std::future::poll_fn(|cx| {
        if matches!(mailbox.borrow().command, Some(Command::Abort)) {
            return Poll::Ready(None);
        }
        read.as_mut().poll(cx).map(Some)
    })
    .await
}

/// Polls `kernel`, each poll a unit unless it ended within one (S1a's units).
async fn counted<F: Future>(kernel: F, units: &mut u64) -> F::Output {
    let mut kernel = std::pin::pin!(kernel);
    std::future::poll_fn(|cx| {
        let splits = work::splits();
        let poll = kernel.as_mut().poll(cx);
        *units += u64::from(work::splits() == splits);
        poll
    })
    .await
}

/// Copies the read's support from history with zeros outside `valid`, a
/// chunk a poll, into storage grown as a whole-support resize grew it.
async fn prepare(
    history: &RefCell<History>,
    support: SampleRange,
    valid: SampleRange,
    audio: &mut Vec<f32>,
) {
    let length = support.len() as usize;
    if length > audio.capacity() {
        // A fresh allocation: `realloc` would copy the last read's samples.
        *audio = Vec::with_capacity(length.max(2 * audio.capacity()));
    }
    audio.clear();
    for at in (support.begin()..support.end()).step_by(CHUNK) {
        let chunk = SampleRange::new(at, (at + CHUNK as i64).min(support.end())).unwrap();
        let start = audio.len();
        audio.resize(start + chunk.len() as usize, 0.0);
        let copied = intersect(chunk, valid);
        if !copied.is_empty() {
            let from = start + (copied.begin() - at) as usize;
            history
                .borrow()
                .copy(copied, &mut audio[from..from + copied.len() as usize]);
        }
        work::checkpoint().await;
    }
}

/// The selected candidates among the read's rows, a chunk a poll; `None`
/// past a verdict's capacity.
async fn selected() -> Option<ArrayVec<CandidateKey, 128>> {
    let rows = TrialRows::lent();
    let mut selected = ArrayVec::new();
    for at in (0..rows.len()).step_by(CHUNK) {
        rows.read(at..(at + CHUNK).min(rows.len()), |chunk| {
            chunk
                .iter()
                .filter(|t| t.selection == TrialSelection::Selected)
                .try_for_each(|t| selected.try_push(t.key))
        })
        .ok()?;
        work::checkpoint().await;
    }
    Some(selected)
}

/// The receiver's permanent driver: it takes one read at a time from the
/// mailbox, owns that read's audio and kernels in its own frame, and posts
/// the read's end there.
async fn drive(
    mailbox: Rc<RefCell<Mailbox>>,
    stores: Rc<Stores>,
    mut scratch: Option<ToneScratch>,
    mut digests: impl OutputDigests,
    none: Digests,
    config: Config,
    mut audio: Vec<f32>,
) {
    loop {
        let a = std::future::poll_fn(|_| {
            let mut m = mailbox.borrow_mut();
            match m.command.take() {
                Some(Command::Read(a)) => Poll::Ready(a),
                other => {
                    m.command = other;
                    Poll::Pending
                }
            }
        })
        .await;
        let event = read(
            a,
            &mailbox,
            &stores,
            scratch.as_mut(),
            &mut digests,
            none,
            &mut audio,
            &config,
        )
        .await;
        mailbox.borrow_mut().event = Some(event);
        // A read's end is a boundary: the next read starts on a later poll.
        work::checkpoint().await;
    }
}

/// Runs one read to its end: preparation, the kernel and completion when
/// its support is complete, each poll bounded (S1b design §2.3); otherwise
/// only its verdict. `none` are the digests of no outputs and no rows.
#[allow(clippy::too_many_arguments)]
async fn read(
    a: Activation,
    mailbox: &RefCell<Mailbox>,
    stores: &Stores,
    mut scratch: Option<&mut ToneScratch>,
    digests: &mut impl OutputDigests,
    none: Digests,
    audio: &mut Vec<f32>,
    config: &Config,
) -> Event {
    let Activation {
        q,
        status,
        support_epochs,
        outputs,
        state,
        floor,
        mut counters,
        generation,
    } = a;
    let support = q.req.support;
    let verdict = |status, d: Digests, count, selected, counters| RxVerdict {
        seq: 0,
        id: q.req.id,
        status,
        support,
        support_epochs,
        selected,
        trials: TrialSummary {
            count,
            digest: d.trials,
        },
        outputs,
        decision_digest: d.decision,
        bits_digest: d.bits,
        counters,
    };
    if status != RxStatus::Complete {
        return Event::Done {
            verdict: verdict(status, none, 0, ArrayVec::new(), counters),
            outputs: None,
            proposal: None,
        };
    }
    if !q.valid.is_empty() {
        counters.copies += stores.history.borrow().pieces(q.valid);
        counters.copy_bytes += 4 * q.valid.len();
        counters.samples_reread += q.valid.len();
    }
    let mut hann = HannWork::default();
    let mut tone_blocks = 0;
    let units = &mut counters.units;
    let body = async {
        prepare(&stores.history, support, q.valid, audio).await;
        if config.rebuild {
            stores.hann.clear();
        }
        let kernel = async {
            if let (true, Some(tones), Some(scratch)) =
                (config.rebuild, &stores.tones, scratch.as_deref_mut())
            {
                tone_blocks += scratch
                    .refill_work(tones, &stores.history, span(q.valid))
                    .await;
                // The refill ends in a unit of its own, as S1a's refill call did.
                work::checkpoint().await;
            }
            let owners = serve::Owners {
                history: &stores.history,
                hann: &stores.hann,
                tones: stores.tones.as_ref().zip(scratch),
                generation,
                floor,
                arithmetic: config.arithmetic,
                hann_work: &mut hann,
                tone_blocks: &mut tone_blocks,
                state: &state,
            };
            serve::serve_work(&q.req, span(support), span(q.valid), audio, owners).await
        };
        let (published, memory) = match counted(kernel, units).await {
            Ok(served) => served,
            Err(e) if e == trials::OVER || e == banks::HELD => return Err(RxFault::Capacity),
            Err(e) => return Err(RxFault::Kernel(e)),
        };
        let selected = selected().await.ok_or(RxFault::Capacity)?;
        let d = digests.digests(Some(&published), TrialRows::lent()).await;
        Ok((published, memory, d, trials::len() as u32, selected))
    };
    let ended = abortable(body, mailbox).await;
    counters.tone_blocks_built = tone_blocks;
    counters.hann_blocks_computed = hann.computed;
    counters.hann_blocks_shared = hann.shared;
    counters.hann_blocks_rebuilt = hann.rebuilt;
    counters.cache_evictions = hann.evictions;
    let Some(ended) = ended else {
        mailbox.borrow_mut().command = None;
        return Event::Aborted(verdict(
            RxStatus::Cancelled,
            none,
            0,
            ArrayVec::new(),
            counters,
        ));
    };
    match ended {
        Ok((published, memory, d, count, selected)) => Event::Done {
            verdict: verdict(status, d, count, selected, counters),
            outputs: Some(published),
            proposal: memory.map(|memory| Proposal {
                base_version: state.memory_version,
                memory,
            }),
        },
        Err(fault) => Event::Fault(fault),
    }
}

impl P1Rx {
    pub fn new(config: Config, mut digests: impl OutputDigests + 'static) -> Result<Self, RxFault> {
        let history_samples = (config.history_samples as usize)
            .div_ceil(SEGMENT as usize)
            .max(1)
            * SEGMENT as usize;
        let slots = config.slots.max(1) as usize;
        let (built, _) = run(async {
            let tones = match config.tones {
                Tones::Request => None,
                Tones::Stream => Some((
                    StreamTones::new_work(history_samples, config.start, config.arithmetic).await?,
                    ToneScratch::new_work(config.arithmetic).await,
                )),
            };
            let hann =
                HannArena::new_work(config.hann_cache_blocks as usize, history_samples).await?;
            let none = digests.digests(None, TrialRows::lent()).await;
            Ok::<_, &'static str>((tones, hann, none))
        });
        let (tones, hann, none) = built.map_err(RxFault::Kernel)?;
        // A read's support fits its history, so preparation never grows this.
        // Writing it commits its pages before any read.
        let mut audio = Vec::with_capacity(history_samples);
        audio.resize(history_samples, 0.0f32);
        std::hint::black_box(audio.as_mut_slice());
        audio.clear();
        let (tones, scratch) = tones.unzip();
        let scratch_bytes = scratch
            .as_ref()
            .map_or((0, 0), |s| (s.side_bytes(), s.core_bytes()));
        let stores = Rc::new(Stores {
            history: RefCell::new(History::new(history_samples, config.start)),
            tones: tones.map(RefCell::new),
            hann,
        });
        let mailbox = Rc::new(RefCell::new(Mailbox::default()));
        Ok(Self {
            config,
            driver: Box::pin(drive(
                Rc::clone(&mailbox),
                Rc::clone(&stores),
                scratch,
                digests,
                none,
                config,
                audio,
            )),
            pool: Some(work::Pool::default()),
            stores,
            scratch: scratch_bytes,
            mailbox,
            active: None,
            queue: VecDeque::with_capacity(slots),
            undisposed: VecDeque::with_capacity(slots),
            slots: (0..slots)
                .map(|_| Slot {
                    generation: 0,
                    held: Held::Free,
                })
                .collect(),
            state: Rc::default(),
            // With the live one, `slots + 2` (S1b design §2.1).
            spare: (0..slots + 1).map(|_| Rc::default()).collect(),
            retired: Vec::with_capacity(slots + 1),
            connect_gen: config.connect_gen,
            ordinals: Sequence::default(),
            verdicts: Sequence::default(),
            dispositions: Sequence::default(),
            drained: VecDeque::with_capacity(slots),
            trials: Vec::with_capacity(if config.trials { TRIAL_ROWS_MAX } else { 0 }),
            totals: WorkCounters::default(),
            high_water: 0,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Work summed over the run, ingest included.
    pub fn counters(&self) -> &WorkCounters {
        &self.totals
    }

    pub fn storage(&self) -> Storage {
        let tones = self.stores.tones.as_ref().map(RefCell::borrow);
        let lent = self.active.as_ref().and_then(|a| a.rows.as_ref());
        Storage {
            history: self.stores.history.borrow().bytes(),
            tones: tones.as_ref().map_or(0, |t| t.bytes()),
            side: self.scratch.0,
            read_core: self.scratch.1,
            hann: self.stores.hann.bytes(),
            hann_index: self.stores.hann.index_bytes(),
            trials: (self.trials.capacity() + lent.map_or(0, Vec::capacity))
                * std::mem::size_of::<TrialRow>(),
            pool: self.pool.as_ref().map_or(0, work::Pool::bytes),
            versions: (1 + self.spare.capacity()) * size_of::<P1State>(),
            driver: size_of_val(&*self.driver),
        }
    }

    /// The read in flight's stage and the checkpoint its last poll ended at.
    pub fn checkpoint(&self) -> Option<(usize, Option<(&'static str, u32)>)> {
        let a = self.active.as_ref().filter(|a| a.cancelled.is_none())?;
        Some((a.poll.stage, a.poll.unit_end))
    }

    /// The lowest sample a queued or in-flight request still reads.
    fn needed(&self) -> i64 {
        let active = self.active.iter().filter(|a| a.cancelled.is_none());
        active
            .map(|a| a.valid.begin())
            .chain(self.queue.iter().map(|q| q.valid.begin()))
            .min()
            .unwrap_or(i64::MAX)
    }

    fn reclaim(&mut self, slot: u32) {
        let s = &mut self.slots[slot as usize];
        let held = match s.generation.checked_add(1) {
            Some(generation) => {
                s.generation = generation;
                std::mem::replace(&mut s.held, Held::Free)
            }
            // A generation never repeats, so this slot stays out of use.
            None => std::mem::replace(&mut s.held, Held::Reserved),
        };
        if let Held::Published(outputs) = held {
            let _pool = work::pooled(&mut self.pool);
            serve::recycle(outputs);
        }
    }

    fn disposition(
        &mut self,
        id: RequestId,
        kind: DispositionKind,
    ) -> Result<Disposition, RxFault> {
        Ok(Disposition {
            seq: self.dispositions.issue()?,
            id,
            kind,
        })
    }

    /// Hands the head request to the driver, with its status decided from
    /// the history as it stands.
    fn activate(&mut self, q: Queued) {
        let history = self.stores.history.borrow();
        let support = q.req.support;
        let (first, support_epochs) = if q.valid.is_empty() {
            (history.epochs(), history.epochs())
        } else {
            (
                history.epochs_at(q.valid.begin()),
                history.epochs_at(q.valid.end() - 1),
            )
        };
        let status = if let Some(missing) = history.missing(q.valid) {
            RxStatus::Incomplete { missing }
        } else if history.finished() && support.end() > history.end() {
            RxStatus::Incomplete {
                missing: SampleRange::new(history.end().max(support.begin()), support.end())
                    .unwrap(),
            }
        } else if first != support_epochs {
            RxStatus::Stale
        } else {
            RxStatus::Complete
        };
        let floor = history.floor();
        drop(history);
        let rows = self.config.trials.then(|| {
            let mut rows = std::mem::take(&mut self.trials);
            rows.clear();
            rows
        });
        self.active = Some(Active {
            id: q.req.id,
            kind: q.req.params.kind(),
            polls: 0,
            valid: q.valid,
            slot: q.slot,
            poll: work::PollState::default(),
            rows,
            cancelled: None,
        });
        let a = Activation {
            outputs: OutputsRef {
                slot: q.slot,
                generation: self.slots[q.slot as usize].generation,
            },
            q,
            status,
            support_epochs,
            state: Rc::clone(&self.state),
            floor,
            counters: WorkCounters {
                history_high_water_samples: self.high_water,
                ..WorkCounters::default()
            },
            generation: u64::from(self.connect_gen),
        };
        self.mailbox.borrow_mut().command = Some(Command::Read(a));
    }

    /// Polls the driver with the read's own thread state installed until
    /// the read ends, or for `limit` polls; the read's end, if it reached one.
    fn poll_driver(&mut self, limit: Option<NonZeroU32>) -> Option<Event> {
        let active = self.active.as_mut().unwrap();
        let _pool = work::pooled(&mut self.pool);
        let _poll = work::PollScope::enter(&mut active.poll);
        let _rows = trials::resume(&mut active.rows);
        let _resumable = work::Resumable::enter();
        let mut cx = Context::from_waker(Waker::noop());
        let mut polls = 0;
        loop {
            // The driver loops for the receiver's life; it never completes.
            let _ = self.driver.as_mut().poll(&mut cx);
            work::unit_done();
            active.polls += 1;
            self.totals.polls += 1;
            // An event is kilobytes; only an ended read moves it.
            if self.mailbox.borrow().event.is_some() {
                return self.mailbox.borrow_mut().event.take();
            }
            polls += 1;
            if limit.is_some_and(|k| polls >= k.get()) {
                return None;
            }
        }
    }

    /// Drops the read in flight at its checkpoint without another arithmetic
    /// poll; returns its verdict, cancelled, with the work it did.
    fn abort(&mut self) -> Result<RxVerdict, RxFault> {
        self.mailbox.borrow_mut().command = Some(Command::Abort);
        let Some(Event::Aborted(mut verdict)) = self.poll_driver(Some(NonZeroU32::MIN)) else {
            return Err(RxFault::Kernel("the driver passed an abort"));
        };
        let active = self.active.as_mut().unwrap();
        if let Some(rows) = active.rows.take() {
            self.trials = rows;
        }
        verdict.counters.polls = active.polls;
        let slot = active.slot;
        self.absorb(&verdict.counters);
        self.reclaim(slot);
        Ok(verdict)
    }

    fn deliver(&mut self, event: Event) -> Result<StepOutcome, RxFault> {
        let active = self.active.take().unwrap();
        if let Some(rows) = active.rows {
            self.trials = rows;
        }
        match event {
            Event::Done {
                mut verdict,
                outputs,
                proposal,
            } => {
                verdict.counters.polls = active.polls;
                match outputs {
                    Some(o) => self.slots[active.slot as usize].held = Held::Published(o),
                    // The reference dies with the slot's generation.
                    None => self.reclaim(active.slot),
                }
                self.undisposed.push_back(Undisposed {
                    id: active.id,
                    proposal,
                });
                self.absorb(&verdict.counters);
                self.issue(verdict)
            }
            Event::Fault(fault) => {
                self.reclaim(active.slot);
                Err(fault)
            }
            Event::Aborted(_) => Err(RxFault::Kernel("the driver aborted unasked")),
        }
    }

    /// Adds a read's counters to the totals, which took its polls as each
    /// step made them.
    fn absorb(&mut self, read: &WorkCounters) {
        self.totals.absorb(&WorkCounters { polls: 0, ..*read });
    }

    fn issue(&mut self, mut verdict: RxVerdict) -> Result<StepOutcome, RxFault> {
        verdict.seq = self.verdicts.issue()?;
        Ok(StepOutcome::Verdict(verdict))
    }

    /// Runs `f` with the pool lent, so the leased storage it drops, such as
    /// memory and proposals, goes back to it.
    fn lent<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let mut pool = self.pool.take();
        let lent = work::pooled(&mut pool);
        let out = f(self);
        drop(lent);
        self.pool = pool;
        out
    }

    /// Room to install a version: the live store when no read holds it,
    /// otherwise a spare, retired versions no read holds going back first.
    fn version_room(&mut self) -> Result<(), RxFault> {
        if Rc::get_mut(&mut self.state).is_some() {
            return Ok(());
        }
        let mut i = 0;
        while i < self.retired.len() {
            if Rc::strong_count(&self.retired[i]) == 1 {
                let v = self.retired.swap_remove(i);
                self.spare.push(v);
            } else {
                i += 1;
            }
        }
        if self.spare.is_empty() {
            return Err(RxFault::Capacity);
        }
        Ok(())
    }

    /// Installs `state` as the live state: in place when no read holds the
    /// current one, otherwise in a spare version store, leaving that read's
    /// snapshot as it was. The stores were allocated with the receiver.
    fn install(&mut self, state: P1State) -> Result<(), RxFault> {
        self.version_room()?;
        self.lent(|rx| match Rc::get_mut(&mut rx.state) {
            Some(live) => *live = state,
            None => {
                let mut next = rx.spare.pop().unwrap();
                *Rc::get_mut(&mut next).expect("a spare version is unshared") = state;
                let held = std::mem::replace(&mut rx.state, next);
                rx.retired.push(held);
            }
        });
        Ok(())
    }

    fn find_queued(&self, id: RequestId) -> Option<usize> {
        self.queue.iter().position(|q| q.req.id == id)
    }

    fn find_undisposed(&self, id: RequestId) -> Option<usize> {
        self.undisposed.iter().position(|u| u.id == id)
    }
}

impl PreparedRx for P1Rx {
    fn ingest(&mut self, block: &CaptureBlock, pcm: &[f32]) -> Result<IngestReceipt, RxFault> {
        if self.stores.tones.is_some() {
            // Refused before anything is stored, so history and bank agree.
            let (checked, units) = run(p1_tones::check_samples_work(pcm));
            checked.map_err(RxFault::Kernel)?;
            self.totals.units += units;
        }
        let needed = self.needed();
        let accepted = self
            .stores
            .history
            .borrow_mut()
            .ingest(block, pcm, needed)?;
        if let Some(tones) = &self.stores.tones {
            let mut tones = tones.borrow_mut();
            let built = tones.built();
            let ((), units) = run(tones.push_work(accepted.begin(), pcm));
            self.totals.tone_blocks_built += tones.built() - built;
            self.totals.units += units;
        }
        self.totals.samples_ingested += accepted.len();
        let history = self.stores.history.borrow();
        if needed != i64::MAX {
            self.high_water = self
                .high_water
                .max(history.end().saturating_sub(needed) as u64);
            self.totals.history_high_water_samples = self.high_water;
        }
        Ok(IngestReceipt {
            block_seq: block.block_seq,
            accepted,
            retired_floor: history.floor().min(needed),
            history_samples: history.samples() as u32,
            epochs: history.epochs(),
        })
    }

    fn submit(&mut self, req: &RxRequest) -> Result<(), RxFault> {
        if req.id.connect_gen() != self.connect_gen {
            return Err(RxFault::Stale);
        }
        let mut ordinals = self.ordinals;
        ordinals.accept(u64::from(req.id.ordinal()))?;
        let valid = intersect(req.valid, req.support);
        let floor = self.stores.history.borrow().floor();
        if !valid.is_empty() && valid.begin() < floor {
            return Err(RxFault::CoverageLost {
                id: req.id,
                range: SampleRange::new(valid.begin(), floor.min(valid.end())).unwrap(),
            });
        }
        let requests =
            self.queue.len() + self.undisposed.len() + usize::from(self.active.is_some());
        if requests == self.slots.len() {
            return Err(RxFault::Capacity);
        }
        let slot = self
            .slots
            .iter()
            .position(|s| matches!(s.held, Held::Free))
            .ok_or(RxFault::Capacity)?;
        self.slots[slot].held = Held::Reserved;
        self.queue.push_back(Queued {
            req: req.clone(),
            valid,
            slot: slot as u32,
        });
        self.ordinals = ordinals;
        Ok(())
    }

    fn step(&mut self) -> Result<StepOutcome, RxFault> {
        match &mut self.active {
            Some(a) => {
                if let Some(verdict) = a.cancelled.take() {
                    self.active = None;
                    return self.issue(verdict);
                }
            }
            None => {
                let Some(head) = self.queue.front() else {
                    return Ok(StepOutcome::Idle);
                };
                let until = head.req.support.end();
                let history = self.stores.history.borrow();
                if until > history.end() && !history.finished() {
                    return Ok(StepOutcome::WaitingForSupport { until });
                }
                drop(history);
                let q = self.queue.pop_front().unwrap();
                self.activate(q);
            }
        }
        let kind = self.active.as_ref().unwrap().kind;
        match self.poll_driver(self.config.unit_policy.map(|p| p.k(kind))) {
            Some(event) => self.deliver(event),
            None => Ok(StepOutcome::Yielded),
        }
    }

    fn commit(&mut self, id: RequestId) -> Result<Disposition, RxFault> {
        let i = self
            .find_undisposed(id)
            .ok_or(RxFault::NotDisposable { id })?;
        if let Some(p) = &self.undisposed[i].proposal {
            if p.base_version != self.state.memory_version {
                return Err(RxFault::Stale);
            }
            let memory_version = self
                .state
                .memory_version
                .checked_add(1)
                .ok_or(ArithmeticFault::Overflow)?;
            // Refused for room, the proposal stays undisposed.
            self.version_room()?;
            let p = self.undisposed[i].proposal.take().unwrap();
            self.install(P1State {
                memory: p.memory,
                memory_version,
            })?;
        }
        let gone = self.undisposed.remove(i);
        self.lent(|_| drop(gone));
        self.disposition(id, DispositionKind::Committed)
    }

    fn cancel(&mut self, id: RequestId) -> Result<Disposition, RxFault> {
        if self
            .active
            .as_ref()
            .is_some_and(|a| a.id == id && a.cancelled.is_none())
        {
            let verdict = self.abort()?;
            self.active.as_mut().unwrap().cancelled = Some(verdict);
        } else if let Some(i) = self.find_queued(id) {
            let q = self.queue.remove(i).unwrap();
            self.reclaim(q.slot);
        } else {
            let i = self
                .find_undisposed(id)
                .ok_or(RxFault::NotDisposable { id })?;
            let gone = self.undisposed.remove(i);
            self.lent(|_| drop(gone));
        }
        self.disposition(id, DispositionKind::Cancelled)
    }

    fn clear_memory(&mut self) -> Result<(), RxFault> {
        let memory_version = self
            .state
            .memory_version
            .checked_add(1)
            .ok_or(ArithmeticFault::Overflow)?;
        match Rc::get_mut(&mut self.state) {
            Some(live) => {
                let lanes = std::mem::take(&mut live.memory.lanes);
                live.memory_version = memory_version;
                self.lent(|_| drop(lanes));
            }
            None => self.install(P1State {
                memory: PacketMemory {
                    lanes: Default::default(),
                    next_copy: self.state.memory.next_copy,
                },
                memory_version,
            })?,
        }
        Ok(())
    }

    fn reset(&mut self, connect_gen: u32, start: i64) -> Result<(), RxFault> {
        let expected = u64::from(self.connect_gen) + 1;
        if u64::from(connect_gen) != expected {
            return Err(SeqFault {
                expected,
                got: u64::from(connect_gen),
            }
            .into());
        }
        // Undisposed requests finished before the one in flight began, and
        // it before every queued one.
        while let Some(u) = self.undisposed.pop_front() {
            let d = self.disposition(u.id, DispositionKind::Cancelled)?;
            self.drained.push_back(d);
            self.lent(|_| drop(u));
        }
        if let Some(a) = &self.active {
            // A cancelled read was disposed already; its verdict is suppressed.
            if a.cancelled.is_none() {
                let id = a.id;
                self.abort()?;
                let d = self.disposition(id, DispositionKind::Cancelled)?;
                self.drained.push_back(d);
            }
            self.active = None;
        }
        while let Some(q) = self.queue.pop_front() {
            self.reclaim(q.slot);
            let d = self.disposition(q.req.id, DispositionKind::Cancelled)?;
            self.drained.push_back(d);
        }
        self.clear_memory()?;
        self.stores.hann.clear();
        self.stores.history.borrow_mut().retire_before(start);
        self.connect_gen = connect_gen;
        self.ordinals = Sequence::default();
        Ok(())
    }

    fn finish(&mut self, final_sample: i64) -> Result<(), RxFault> {
        self.stores.history.borrow_mut().finish(final_sample)
    }

    fn drain_dispositions(&mut self, out: &mut [Disposition]) -> usize {
        let n = out.len().min(self.drained.len());
        for (o, d) in out.iter_mut().zip(self.drained.drain(..n)) {
            *o = d;
        }
        n
    }

    fn outputs(&self, r: OutputsRef) -> Option<&RxOutputs> {
        match self.slots.get(r.slot as usize)? {
            Slot {
                generation,
                held: Held::Published(outputs),
            } if *generation == r.generation => Some(outputs),
            _ => None,
        }
    }

    fn release(&mut self, r: OutputsRef) {
        if self.outputs(r).is_some() {
            self.reclaim(r.slot);
        }
    }
}

impl Snapshot for P1Rx {
    fn state(&self) -> &P1State {
        &self.state
    }

    /// Harness only, on an idle receiver.
    fn restore(&mut self, s: P1State) {
        self.install(s).expect("restore runs on an idle receiver");
    }
}
