// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The continuous shared banks (S1 design §3.3): the stream-origin mark/space
//! tones with their side bank, and the Hann block arena. Both read samples
//! from [`History`] and change owners only, never arithmetic.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;

use super::history::{History, SEGMENT};
use crate::receive::coordinates::Span;
use crate::receive::p1_hann::{self, Block, Blocks, Fixed, Key, Profile, Tables};
use crate::receive::p1_tones::{
    self, Arithmetic, Pair, Prefixes, Readout, Series, Store, ToneCore, ZERO,
};

const SIDE: usize = 2 * SEGMENT as usize;
const SEGMENT_BLOCKS: usize = SEGMENT as usize / 8;

/// Endpoints and prefixes indexed by absolute sample modulo the history.
struct Ring {
    endpoints: Vec<Pair>,
    blocks: Vec<Pair>,
    corrections: Vec<Pair>,
    built: u64,
}

impl Ring {
    fn endpoint_index(&self, sample: i64) -> usize {
        sample.rem_euclid(self.endpoints.len() as i64) as usize
    }

    fn prefix_index(&self, position: i64) -> usize {
        position.div_euclid(8).rem_euclid(self.blocks.len() as i64) as usize
    }
}

impl Store for Ring {
    fn endpoints(&mut self, position: i64, count: usize) -> &mut [Pair] {
        let at = self.endpoint_index(position);
        &mut self.endpoints[at..at + count]
    }

    fn prefix(&mut self, position: i64) -> (&mut Pair, &mut Pair) {
        let at = self.prefix_index(position);
        self.built += 1;
        (&mut self.blocks[at], &mut self.corrections[at])
    }
}

/// The at most two segments a request's `valid` edges cut, rebuilt with
/// zeros outside `valid`. Slot 1's prefixes start where slot 0's final one
/// sits, a position no read of slot 1 takes as a left prefix.
struct Side {
    endpoints: Vec<Pair>,
    blocks: Vec<Pair>,
    corrections: Vec<Pair>,
    segments: [Option<i64>; 2],
    slot: usize,
    built: u64,
}

impl Side {
    fn base(&self, slot: usize) -> i64 {
        self.segments[slot].unwrap() * SEGMENT
    }

    fn endpoint(&self, slot: usize, sample: i64) -> &Pair {
        &self.endpoints[slot * SEGMENT as usize + (sample - self.base(slot)) as usize]
    }

    fn prefix_index(&self, slot: usize, position: i64) -> usize {
        slot * SEGMENT_BLOCKS + ((position - self.base(slot)) / 8) as usize
    }
}

impl Store for Side {
    fn endpoints(&mut self, position: i64, count: usize) -> &mut [Pair] {
        let at = self.slot * SEGMENT as usize + (position - self.base(self.slot)) as usize;
        &mut self.endpoints[at..at + count]
    }

    fn prefix(&mut self, position: i64) -> (&mut Pair, &mut Pair) {
        let at = self.prefix_index(self.slot, position);
        self.built += 1;
        (&mut self.blocks[at], &mut self.corrections[at])
    }
}

/// The 1400/1600 Hz bank at stream coordinates: endpoints reset every 8 and
/// prefixes every 4096 absolute samples, so a segment's state depends on its
/// own samples alone and is shared by every request whose `valid` covers it.
/// Only ingest pushes its core; reads keep their own in [`ToneScratch`].
pub(crate) struct StreamTones {
    core: ToneCore,
    end: i64,
    ring: Ring,
}

/// One read's private tone state: a core of its own, so a read never touches
/// the running sums ingest continues, and the side bank of its edge segments.
pub(crate) struct ToneScratch {
    core: ToneCore,
    side: Side,
}

#[derive(Clone, Copy, PartialEq)]
enum Segment {
    Shared,
    Side(usize),
    Zero,
}

/// One request's read of the stream identity: a fresh bank from
/// `4096·⌊support.begin/4096⌋` holding the request's samples inside `valid`
/// and zeros elsewhere.
struct View<'a> {
    ring: &'a Ring,
    side: &'a Side,
    support: Span,
    valid: Span,
}

impl View<'_> {
    fn segment(&self, k: i64) -> Segment {
        if let Some(slot) = self.side.segments.iter().position(|s| *s == Some(k)) {
            return Segment::Side(slot);
        }
        let (lo, hi) = (k * SEGMENT, (k + 1) * SEGMENT);
        if self.valid.start <= lo && hi <= self.valid.end {
            Segment::Shared
        } else {
            Segment::Zero
        }
    }

    /// The prefix at `position` closes the segment before it when `position`
    /// is a segment edge, so it belongs to that segment.
    fn owner(position: i64) -> i64 {
        (position - 1).div_euclid(SEGMENT)
    }
}

impl Prefixes for View<'_> {
    fn support(&self) -> Span {
        self.support
    }

    fn block(&self, position: i64) -> &Pair {
        match self.segment(Self::owner(position)) {
            Segment::Shared => &self.ring.blocks[self.ring.prefix_index(position)],
            Segment::Side(slot) => &self.side.blocks[self.side.prefix_index(slot, position)],
            Segment::Zero => &ZERO,
        }
    }

    fn correction(&self, position: i64) -> &Pair {
        match self.segment(Self::owner(position)) {
            Segment::Shared => &self.ring.corrections[self.ring.prefix_index(position)],
            Segment::Side(slot) => &self.side.corrections[self.side.prefix_index(slot, position)],
            Segment::Zero => &ZERO,
        }
    }

    fn endpoint(&self, sample: i64) -> &Pair {
        match self.segment(sample.div_euclid(SEGMENT)) {
            Segment::Shared => &self.ring.endpoints[self.ring.endpoint_index(sample)],
            Segment::Side(slot) => self.side.endpoint(slot, sample),
            Segment::Zero => &ZERO,
        }
    }
}

/// Copies `samples.len()` samples from `from` out of history, with zeros
/// outside `valid`, in one borrow.
fn copy_valid(history: &RefCell<History>, from: i64, valid: Span, samples: &mut [f32]) {
    let history = history.borrow();
    for (i, x) in samples.iter_mut().enumerate() {
        let s = from + i as i64;
        *x = if valid.start <= s && s < valid.end {
            history.sample(s)
        } else {
            0.0
        };
    }
}

impl StreamTones {
    pub(crate) async fn new_work(
        history_samples: usize,
        start: i64,
        arithmetic: Arithmetic,
    ) -> Result<Self, &'static str> {
        Arithmetic::from_id(arithmetic.id())?;
        crate::receive::p1_neon::check_environment()?;
        let blocks = history_samples / 8 + 1;
        Ok(Self {
            core: ToneCore::new_work(crate::receive::p1_connect::fixed_pair(), arithmetic).await,
            end: start,
            ring: Ring {
                endpoints: vec![ZERO; history_samples],
                blocks: vec![ZERO; blocks],
                corrections: vec![ZERO; blocks],
                built: 0,
            },
        })
    }

    /// Ring bytes, which §3.3 bounds by `16·H + 32·(H/8 + 1)`.
    pub(crate) fn bytes(&self) -> usize {
        (self.ring.endpoints.capacity()
            + self.ring.blocks.capacity()
            + self.ring.corrections.capacity())
            * size_of::<Pair>()
    }

    /// Prefix blocks the stream has built.
    pub(crate) fn built(&self) -> u64 {
        self.ring.built
    }

    /// Pushes samples from `start`. A later start than the last end is a gap:
    /// the sums reset at every absolute 8 and 4096, and no shared read takes
    /// the segment the gap ends in, so nothing from before it is ever read.
    /// The samples have passed `check_samples_work`.
    pub(crate) async fn push_work(&mut self, start: i64, samples: &[f32]) {
        self.end = start;
        for chunk in samples.chunks(256) {
            self.core.push(&mut self.ring, &mut self.end, chunk);
            crate::receive::work::checkpoint().await;
        }
    }
}

impl ToneScratch {
    pub(crate) async fn new_work(arithmetic: Arithmetic) -> Self {
        Self {
            core: ToneCore::new_work(crate::receive::p1_connect::fixed_pair(), arithmetic).await,
            side: Side {
                endpoints: vec![ZERO; SIDE],
                blocks: vec![ZERO; SIDE / 8 + 1],
                corrections: vec![ZERO; SIDE / 8 + 1],
                segments: [None; 2],
                slot: 0,
                built: 0,
            },
        }
    }

    pub(crate) fn side_bytes(&self) -> usize {
        (self.side.endpoints.capacity()
            + self.side.blocks.capacity()
            + self.side.corrections.capacity())
            * size_of::<Pair>()
    }

    /// The private core with its oscillator tables.
    pub(crate) fn core_bytes(&self) -> usize {
        size_of::<ToneCore>() + self.core.oscillator_bytes()
    }

    /// Magnitudes of every `sps` window of `support`, read as the stream
    /// identity; returns the prefix blocks the side bank rebuilt. Each store
    /// is borrowed for one block of samples or windows, never across a
    /// checkpoint, so ingest can run between any two polls of the read.
    pub(crate) async fn read_work(
        &mut self,
        tones: &RefCell<StreamTones>,
        history: &RefCell<History>,
        support: Span,
        valid: Span,
        sps: usize,
        readout: Readout,
    ) -> Result<(Series, u64), &'static str> {
        let length = (support.end - support.start) as usize;
        p1_tones::check_read(support.start, length, sps)?;
        let built = self.side.built;
        self.rebuild_work(history, support, valid).await;
        let built = self.side.built - built;
        let origin = support.start.div_euclid(SEGMENT) * SEGMENT;
        let whole = Span::new(origin, (support.end - origin) as usize)?;
        let arithmetic = self.core.arithmetic();
        let side = &self.side;
        let series = p1_tones::read_blocks_work(support, (0, 0), sps, readout, |block, out| {
            let tones = tones.borrow();
            let view = View {
                ring: &tones.ring,
                side,
                support: whole,
                valid,
            };
            match arithmetic {
                Arithmetic::Scalar => {
                    p1_tones::read_windows_into::<false, _>(&view, block, sps, readout, out)
                }
                Arithmetic::Neon => {
                    p1_tones::read_windows_into::<true, _>(&view, block, sps, readout, out)
                }
            }
        })
        .await?;
        Ok((series, built))
    }

    /// Recomputes the ring segments `valid` wholly covers from history, as a
    /// bank built for this request alone would hold them, with this read's
    /// core; returns the prefix blocks built. Each segment starts on a 4096
    /// edge, where every sum resets. Ingest never writes these segments again
    /// while the read needs them, so it may run between any two polls.
    pub(crate) async fn refill_work(
        &mut self,
        tones: &RefCell<StreamTones>,
        history: &RefCell<History>,
        valid: Span,
    ) -> u64 {
        let mut built = 0;
        let mut end = (valid.start + SEGMENT - 1).div_euclid(SEGMENT) * SEGMENT;
        let stop = valid.end.div_euclid(SEGMENT) * SEGMENT;
        let mut chunk = [0.0f32; 256];
        while end < stop {
            let count = (stop - end).min(256) as usize;
            copy_valid(history, end, valid, &mut chunk[..count]);
            {
                let ring = &mut tones.borrow_mut().ring;
                let before = ring.built;
                self.core.push(ring, &mut end, &chunk[..count]);
                built += ring.built - before;
            }
            crate::receive::work::checkpoint().await;
        }
        built
    }

    /// Rebuilds the segments `valid` intersects without covering, up to the
    /// support's end. Each starts on a 4096 edge, where every sum resets.
    async fn rebuild_work(&mut self, history: &RefCell<History>, support: Span, valid: Span) {
        self.side.segments = [None; 2];
        if valid.start >= valid.end {
            return;
        }
        let first = valid.start.div_euclid(SEGMENT);
        let last = (valid.end - 1).div_euclid(SEGMENT);
        let cut = |k: i64| valid.start > k * SEGMENT || valid.end < (k + 1) * SEGMENT;
        let mut slot = 0;
        for k in [first, last] {
            if !cut(k) || self.side.segments[..slot].contains(&Some(k)) {
                continue;
            }
            self.side.segments[slot] = Some(k);
            self.side.slot = slot;
            let mut end = k * SEGMENT;
            let stop = ((k + 1) * SEGMENT).min(support.end);
            let mut chunk = [0.0f32; 256];
            while end < stop {
                let count = (stop - end).min(256) as usize;
                copy_valid(history, end, valid, &mut chunk[..count]);
                self.core.push(&mut self.side, &mut end, &chunk[..count]);
                crate::receive::work::checkpoint().await;
            }
            slot += 1;
        }
    }
}

/// Counts one profile's block traffic through the arena.
#[derive(Default)]
pub(crate) struct HannWork {
    pub(crate) computed: u64,
    pub(crate) shared: u64,
    pub(crate) rebuilt: u64,
    pub(crate) evictions: u64,
}

pub(crate) const HELD: &str = "every Hann block is held";
const REFILL_HELD: &str = "a Hann block refilled while a lease holds it";

/// Preallocated Hann blocks keyed as N4026 keys them, evicted FIFO past any
/// block a profile still holds. A profile holds a block by cloning its `Rc`,
/// so the count above one is the block's pin and its release is a drop, on
/// every path a read can end by.
pub(crate) struct HannArena {
    tables: Tables,
    cache: RefCell<Cache>,
}

struct Cache {
    slab: Vec<Rc<Block>>,
    keys: Vec<Key>,
    used: usize,
    index: HashMap<Key, u32, Fixed>,
    order: VecDeque<u32>,
    evicted: HashSet<Key, Fixed>,
}

/// The arena as one profile reads it. Each call borrows the cache and the
/// history for its own extent only, so ingest may run between polls.
struct ArenaBlocks<'a> {
    cache: &'a RefCell<Cache>,
    history: &'a RefCell<History>,
    generation: u64,
    valid: Span,
    /// The history floor when the read began, below which no block is asked again.
    floor: i64,
    work: &'a mut HannWork,
}

impl Blocks for ArenaBlocks<'_> {
    type Held = Rc<Block>;

    fn hold(&mut self, tables: &Tables, start: i64) -> Result<(Rc<Block>, bool), &'static str> {
        let key = Key::new(self.generation, start, self.valid);
        let cache = &mut *self.cache.borrow_mut();
        if let Some(&slot) = cache.index.get(&key) {
            self.work.shared += 1;
            return Ok((Rc::clone(&cache.slab[slot as usize]), true));
        }
        let slot = if cache.used < cache.slab.len() {
            cache.used += 1;
            (cache.used - 1) as u32
        } else {
            let mut turns = cache.order.len();
            loop {
                if turns == 0 {
                    return Err(HELD);
                }
                turns -= 1;
                let oldest = cache.order.pop_front().unwrap();
                if Rc::strong_count(&cache.slab[oldest as usize]) == 1 {
                    let old = cache.keys[oldest as usize];
                    cache.index.remove(&old);
                    if cache.evicted.len() == cache.evicted.capacity() {
                        // A block below the history floor is never asked again.
                        let floor = self.floor;
                        cache
                            .evicted
                            .retain(|k| k.start() + p1_hann::HOP as i64 > floor);
                        // Past its preallocation the set forgets, so a rebuild
                        // may go uncounted but the storage stays bounded.
                        if cache.evicted.len() == cache.evicted.capacity() {
                            cache.evicted.clear();
                        }
                    }
                    cache.evicted.insert(old);
                    self.work.evictions += 1;
                    break oldest;
                }
                cache.order.push_back(oldest);
            }
        };
        let history = self.history.borrow();
        // Nothing holds an unpinned or never-used block, so this refills in place.
        *Rc::get_mut(&mut cache.slab[slot as usize]).ok_or(REFILL_HELD)? =
            tables.block(&key.samples(|s| history.sample(s)));
        cache.keys[slot as usize] = key;
        cache.index.insert(key, slot);
        cache.order.push_back(slot);
        self.work.computed += 1;
        if cache.evicted.remove(&key) {
            self.work.rebuilt += 1;
        }
        Ok((Rc::clone(&cache.slab[slot as usize]), false))
    }

    fn block<'a>(&'a self, held: &'a Rc<Block>) -> &'a Block {
        held
    }

    fn release(&mut self, held: Rc<Block>) {
        drop(held);
    }
}

impl HannArena {
    /// `history_samples` sizes the evicted set: one key per block start the
    /// history can still serve.
    pub(crate) async fn new_work(
        blocks: usize,
        history_samples: usize,
    ) -> Result<Self, &'static str> {
        crate::receive::p1_neon::check_hann_environment()?;
        if blocks < p1_hann::BLOCKS {
            return Err("Hann arena smaller than one frame");
        }
        let empty = Key::new(u64::MAX, 0, Span::new(0, 0)?);
        Ok(Self {
            tables: Tables::new_work().await,
            cache: RefCell::new(Cache {
                slab: (0..blocks)
                    .map(|_| Rc::new([[[0.0; 2]; 3]; p1_hann::BINS]))
                    .collect(),
                keys: vec![empty; blocks],
                used: 0,
                index: HashMap::with_capacity_and_hasher(blocks, Fixed::default()),
                order: VecDeque::with_capacity(blocks),
                evicted: HashSet::with_capacity_and_hasher(
                    blocks.max(history_samples / p1_hann::HOP),
                    Fixed::default(),
                ),
            }),
        })
    }

    /// The slab, which §3.3 bounds by `hann_cache_blocks × 2160` bytes.
    pub(crate) fn bytes(&self) -> usize {
        self.cache.borrow().slab.capacity() * size_of::<Block>()
    }

    /// The index, order, keys, evicted set and each block's `Rc` pointer and
    /// counts, at their preallocation.
    pub(crate) fn index_bytes(&self) -> usize {
        let c = self.cache.borrow();
        let key = size_of::<Key>();
        c.index.capacity() * (key + size_of::<u32>())
            + c.order.capacity() * size_of::<u32>()
            + c.keys.capacity() * key
            + c.slab.capacity() * (size_of::<Rc<Block>>() + 2 * size_of::<usize>())
            + c.evicted.capacity() * key
    }

    /// Forgets every block, keeping the storage. No read holds one: reset
    /// drops the read in flight first, and a rebuilt read clears before it holds.
    pub(crate) fn clear(&self) {
        let c = &mut *self.cache.borrow_mut();
        c.index.clear();
        c.order.clear();
        c.evicted.clear();
        c.used = 0;
    }

    /// The Hann profile of `length` samples from `start`, read from history
    /// with zeros outside `valid`; `floor` is the history floor when the read began.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn profile_work(
        &self,
        history: &RefCell<History>,
        generation: u64,
        start: i64,
        length: usize,
        valid: Span,
        floor: i64,
        work: &mut HannWork,
    ) -> Result<Profile, &'static str> {
        crate::receive::p1_neon::check_hann_environment()?;
        let mut source = ArenaBlocks {
            cache: &self.cache,
            history,
            generation,
            valid,
            floor,
            work,
        };
        p1_hann::profile_work(&self.tables, &mut source, start, length, (0, 0)).await
    }
}
