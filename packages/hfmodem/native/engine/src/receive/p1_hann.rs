// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use std::collections::{HashMap, VecDeque};
use std::hash::BuildHasherDefault;

/// A fixed-key hasher: a table's tombstones, and so when it rehashes, are the
/// same on every run.
pub(crate) type Fixed = BuildHasherDefault<std::hash::DefaultHasher>;

use super::coordinates::Span;
use super::work::{Kept, Lease, Reuse, kept, lease};

pub const STAGE: &str = "RX_STAGE:p1.front_end:v1";
pub const BINS: usize = 45;
pub const HOP: usize = 48;
pub const WINDOW: usize = 960;
/// `rxfront.CS_RANGE` and `CS_RANGE_S` in frames of `HOP`.
const RANGE: f64 = 1e-3;
const RANGE_FRAMES: usize = 50;
pub const MAX_SAMPLES: usize = 16 * 48000;
pub(crate) const BLOCKS: usize = WINDOW / HOP;
const BLOCK_PAIRS: usize = BLOCKS / 2;
const PAIRS: usize = HOP / 2;
const CACHE_BLOCKS: usize = 16384;
pub(super) const LIVE_CACHE_BLOCKS: usize = 4096;
type Complex = [f64; 2];
pub(crate) type Block = [[Complex; 3]; BINS];

/// A block's identity: samples outside `valid_start..valid_end` read as zero,
/// so a padded edge block and a full block at the same start are distinct.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Key {
    generation: u64,
    start: i64,
    valid_start: i64,
    valid_end: i64,
}

impl Key {
    pub(crate) fn new(generation: u64, start: i64, valid: Span) -> Self {
        let end = start + HOP as i64;
        Self {
            generation,
            start,
            valid_start: valid.start.clamp(start, end),
            valid_end: valid.end.clamp(start, end),
        }
    }

    pub(crate) fn start(&self) -> i64 {
        self.start
    }

    /// The block's samples, from `sample` for those inside its valid range.
    pub(crate) fn samples(&self, sample: impl Fn(i64) -> f32) -> [f64; HOP] {
        let mut samples = [0.0; HOP];
        for (n, value) in samples.iter_mut().enumerate() {
            let absolute = self.start + n as i64;
            if absolute >= self.valid_start && absolute < self.valid_end {
                *value = sample(absolute) as f64;
            }
        }
        samples
    }
}

pub struct Profile {
    pub support: Span,
    pub padding: (usize, usize),
    pub p1: Lease<f64>,
    pub wide: Lease<f64>,
    pub centres: Lease<f64>,
    pub magnitudes: Vec<[f64; BINS]>,
    pub computed_blocks: usize,
    pub shared_blocks: usize,
}

impl Profile {
    pub fn allocated_bytes(&self) -> usize {
        (self.p1.capacity() + self.wide.capacity() + self.centres.capacity()) * size_of::<f64>()
            + self.magnitudes.capacity() * size_of::<[f64; BINS]>()
    }
}

fn centred_oscillator(bin: usize, side: usize, twice_sample: i64) -> Complex {
    // f/48000 = bin/960 + {0,-1,+1}/959; reduce before conversion to f64.
    let numerator = bin as i64 * 959 + [0, -960, 960][side];
    let denominator = 2 * 960 * 959;
    let phase = (numerator * twice_sample).rem_euclid(denominator);
    let (sin, cos) =
        super::sincos::sin_cos(-std::f64::consts::TAU * (phase as f64 / denominator as f64));
    [cos, sin]
}

/// The block-local oscillators every block and frame shares.
pub(crate) struct Tables {
    local: Lease<[Complex; PAIRS]>,
    modulation: [Complex; PAIRS],
    window: [Complex; BLOCK_PAIRS],
    rotations: Lease<[Complex; BLOCK_PAIRS]>,
}

impl Tables {
    pub(crate) async fn new_work() -> Self {
        Self {
            local: super::work::collect((7..7 + BINS).map(|bin| {
                std::array::from_fn(|n| centred_oscillator(bin, 0, 2 * n as i64 - (HOP - 1) as i64))
            }))
            .await,
            modulation: std::array::from_fn(|n| {
                centred_oscillator(0, 1, 2 * n as i64 - (HOP - 1) as i64)
            }),
            window: std::array::from_fn(|b| {
                centred_oscillator(0, 1, (2 * b * HOP + HOP) as i64 - WINDOW as i64)
            }),
            rotations: super::work::collect((7..7 + BINS).map(|bin| {
                std::array::from_fn(|b| {
                    centred_oscillator(bin, 0, (2 * b * HOP + HOP) as i64 - WINDOW as i64)
                })
            }))
            .await,
        }
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        self.local.capacity() * size_of::<[Complex; PAIRS]>()
            + size_of_val(&self.modulation)
            + size_of_val(&self.window)
            + self.rotations.capacity() * size_of::<[Complex; BLOCK_PAIRS]>()
    }

    pub(crate) fn block(&self, samples: &[f64; HOP]) -> Block {
        let paired: [[Complex; 3]; PAIRS] = std::array::from_fn(|n| {
            let even = 0.5 * (samples[n] + samples[HOP - 1 - n]);
            let odd = 0.5 * (samples[n] - samples[HOP - 1 - n]);
            let [c, s] = self.modulation[n];
            [[even, odd], [even * c, odd * c], [-odd * s, -even * s]]
        });
        std::array::from_fn(|bin| {
            let mut sum = [[0.0; 2]; 3];
            for (sample, [c, s]) in paired.iter().zip(&self.local[bin]) {
                for term in 0..3 {
                    sum[term][0] += sample[term][0] * c;
                    sum[term][1] += sample[term][1] * s;
                }
            }
            sum
        })
    }
}

/// Where a profile's blocks come from, and how long it holds them.
pub(crate) trait Blocks {
    type Held;
    /// The block at `start` and whether it was shared rather than computed.
    fn hold(&mut self, tables: &Tables, start: i64) -> Result<(Self::Held, bool), &'static str>;
    fn block<'a>(&'a self, held: &'a Self::Held) -> &'a Block;
    fn release(&mut self, held: Self::Held);
}

/// The frames of `length` samples from `start`: block arithmetic is local to
/// each block, so where a block was computed never changes its bits.
pub(crate) async fn profile_work<B: Blocks>(
    tables: &Tables,
    source: &mut B,
    start: i64,
    length: usize,
    padding: (usize, usize),
) -> Result<Profile, &'static str> {
    let support = Span::new(start, length)?;
    let count = if length < WINDOW * 4 {
        0
    } else {
        (length - WINDOW - 1) / HOP + 1
    };
    let mut profile = Profile {
        support,
        padding,
        // Commit output pages during resumable preparation, before the
        // per-block/per-frame numerical units start writing their results.
        p1: super::work::prepared_capacity(count).await,
        wide: super::work::prepared_capacity(count).await,
        centres: super::work::prepared_capacity(count).await,
        magnitudes: if super::work::is_live() {
            Vec::new()
        } else {
            Vec::with_capacity(count)
        },
        computed_blocks: 0,
        shared_blocks: 0,
    };
    if count == 0 {
        return Ok(profile);
    }
    let mut medians: Lease<f64> = super::work::prepared_capacity(count).await;
    let mut peaks: Lease<f64> = super::work::prepared_capacity(count).await;
    let mut blocks = arrayvec::ArrayVec::<B::Held, BLOCKS>::new();
    for frame in 0..count {
        while blocks.len() < BLOCKS {
            let b = frame + blocks.len();
            let (held, shared) = source.hold(tables, start + (b * HOP) as i64)?;
            if shared {
                profile.shared_blocks += 1;
            } else {
                profile.computed_blocks += 1;
            }
            blocks.push(held);
            super::work::checkpoint().await;
        }
        let magnitudes = std::array::from_fn(|bin| {
            let mut sum = [0.0; 2];
            for b in 0..BLOCK_PAIRS {
                let [a, cosine, sine] = source.block(&blocks[b])[bin];
                let [other, other_cosine, other_sine] = source.block(&blocks[BLOCKS - 1 - b])[bin];
                let [c, s] = tables.window[b];
                let left = [
                    a[0] + c * cosine[0] + s * sine[0],
                    a[1] + c * cosine[1] + s * sine[1],
                ];
                let right = [
                    other[0] + c * other_cosine[0] - s * other_sine[0],
                    other[1] + c * other_cosine[1] - s * other_sine[1],
                ];
                let [c, s] = tables.rotations[bin][b];
                sum[0] += c * (left[0] + right[0]) - s * (left[1] - right[1]);
                sum[1] += c * (left[1] + right[1]) + s * (left[0] - right[0]);
            }
            let [re, im] = sum;
            (re * re + im * im).sqrt()
        });
        let mut sorted = magnitudes;
        let (_, median, _) = sorted.select_nth_unstable_by(BINS / 2, f64::total_cmp);
        medians.push(*median);
        peaks.push(magnitudes.iter().copied().fold(0.0, f64::max));
        profile.p1.push((magnitudes[21] + magnitudes[25]) / 2.0);
        profile
            .wide
            .push(magnitudes[32..43].iter().sum::<f64>() / 11.0);
        profile
            .centres
            .push((frame * HOP + WINDOW / 2) as f64 / 48000.0);
        if !super::work::is_live() {
            profile.magnitudes.push(magnitudes);
        }
        source.release(blocks.remove(0));
        super::work::checkpoint().await;
    }
    while !blocks.is_empty() {
        for _ in 0..32.min(blocks.len()) {
            source.release(blocks.pop().unwrap());
        }
        super::work::checkpoint().await;
    }
    // `rxfront.CS_RANGE`: no median is believed more than 60 dB under the
    // loudest bin within `CS_RANGE_S` (50 frames) of it.
    for frame in 0..count {
        let near = peaks[frame.saturating_sub(RANGE_FRAMES)..(frame + RANGE_FRAMES + 1).min(count)]
            .iter()
            .copied()
            .fold(0.0, f64::max);
        let floor = medians[frame].max(near * RANGE) + 1e-12;
        profile.p1[frame] /= floor;
        profile.wide[frame] /= floor;
        if frame % 256 == 255 {
            super::work::checkpoint().await;
        }
    }
    Ok(profile)
}

/// N4026's cache: FIFO eviction that skips a block a profile still holds.
/// Its blocks live in a slab the pool keeps between reads, pinned while held.
#[derive(Default)]
struct Cache {
    slab: Vec<Block>,
    keys: Vec<Key>,
    pins: Vec<u32>,
    index: HashMap<Key, u32, Fixed>,
    order: VecDeque<u32>,
    /// Slots a cleared cache left, none of them held.
    free: Vec<u32>,
}

impl Reuse for Cache {
    fn reuse(&mut self) {
        self.slab.clear();
        self.keys.clear();
        self.pins.clear();
        self.index.clear();
        self.order.clear();
        self.free.clear();
    }
}

struct BankBlocks<'a> {
    generation: u64,
    support: Span,
    samples: &'a [f32],
    cache: &'a mut Cache,
    limit: usize,
}

impl Blocks for BankBlocks<'_> {
    type Held = u32;

    fn hold(&mut self, tables: &Tables, start: i64) -> Result<(u32, bool), &'static str> {
        let key = Key::new(self.generation, start, self.support);
        let cache = &mut *self.cache;
        if let Some(&slot) = cache.index.get(&key) {
            cache.pins[slot as usize] += 1;
            return Ok((slot, true));
        }
        let block = tables
            .block(&key.samples(|absolute| self.samples[(absolute - self.support.start) as usize]));
        let slot = if cache.index.len() == self.limit {
            loop {
                let oldest = cache.order.pop_front().unwrap();
                if cache.pins[oldest as usize] == 0 {
                    cache.index.remove(&cache.keys[oldest as usize]);
                    break oldest;
                }
                cache.order.push_back(oldest);
            }
        } else if let Some(slot) = cache.free.pop() {
            slot
        } else {
            if cache.slab.len() == cache.slab.capacity() {
                // Doubling, but never past the cache's limit.
                let more = cache
                    .slab
                    .len()
                    .max(BLOCKS)
                    .min(self.limit - cache.slab.len());
                cache.slab.reserve_exact(more);
            }
            cache.slab.push(block);
            cache.keys.push(key);
            cache.pins.push(0);
            (cache.slab.len() - 1) as u32
        };
        cache.slab[slot as usize] = block;
        cache.keys[slot as usize] = key;
        cache.pins[slot as usize] = 1;
        cache.index.insert(key, slot);
        cache.order.push_back(slot);
        Ok((slot, false))
    }

    fn block<'a>(&'a self, held: &'a u32) -> &'a Block {
        &self.cache.slab[*held as usize]
    }

    fn release(&mut self, held: u32) {
        self.cache.pins[held as usize] -= 1;
    }
}

pub struct HannBank {
    generation: u64,
    support: Span,
    capacity: usize,
    samples: Lease<f32>,
    tables: Tables,
    cache: Kept<Cache>,
    limit: usize,
}

impl HannBank {
    pub fn new(start: i64, capacity: usize, generation: u64) -> Result<Self, &'static str> {
        super::work::complete(Self::new_work(start, capacity, generation))
    }

    pub async fn new_work(
        start: i64,
        capacity: usize,
        generation: u64,
    ) -> Result<Self, &'static str> {
        super::p1_neon::check_hann_environment()?;
        if capacity > MAX_SAMPLES {
            return Err("Hann history exceeds 16 s limit");
        }
        Span::new(start, capacity)?;
        let limit = if super::work::is_bounded() {
            LIVE_CACHE_BLOCKS
        } else {
            CACHE_BLOCKS
        };
        let mut cache: Kept<Cache> = kept();
        if super::work::is_bounded() {
            // The support's blocks at one alignment, as N4026 sized its order;
            // a kept cache grows past that once, for reads at several alignments.
            let blocks = capacity.div_ceil(HOP).saturating_add(BLOCKS).min(limit);
            cache.slab.reserve(blocks);
            cache.keys.reserve(blocks);
            cache.pins.reserve(blocks);
            cache.index.reserve(blocks);
            cache.order.reserve(blocks);
            cache.free.reserve(blocks);
        }
        Ok(Self {
            generation,
            support: Span::new(start, 0)?,
            capacity,
            samples: lease(capacity),
            tables: Tables::new_work().await,
            cache,
            limit,
        })
    }

    pub async fn clear_cache_work(&mut self) {
        self.unpin();
        let cache = &mut *self.cache;
        while let Some(slot) = cache.order.pop_front() {
            cache.index.remove(&cache.keys[slot as usize]);
            cache.free.push(slot);
            super::work::checkpoint().await;
        }
    }

    /// A bank lends blocks only to the profile it is running, which holds it
    /// `&mut`, so between profiles nothing holds one: pins a dropped or
    /// panicked profile left are released here.
    fn unpin(&mut self) {
        self.cache.pins.fill(0);
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn support(&self) -> Span {
        self.support
    }

    pub fn allocated_bytes(&self) -> usize {
        let c = &self.cache;
        self.samples.capacity() * size_of::<f32>()
            + self.tables.allocated_bytes()
            + c.slab.capacity() * size_of::<Block>()
            + c.keys.capacity() * size_of::<Key>()
            + (c.pins.capacity() + c.order.capacity() + c.free.capacity()) * size_of::<u32>()
            + c.index.capacity() * (size_of::<Key>() + size_of::<u32>())
    }

    pub fn reset(&mut self, start: i64, generation: u64) -> Result<(), &'static str> {
        Span::new(start, self.capacity)?;
        self.samples.clear();
        self.cache.reuse();
        self.support = Span::new(start, 0)?;
        self.generation = generation;
        Ok(())
    }

    pub fn push(&mut self, start: i64, samples: &[f32]) -> Result<(), &'static str> {
        super::work::complete(self.push_work(start, samples))
    }

    pub async fn push_work(&mut self, start: i64, samples: &[f32]) -> Result<(), &'static str> {
        if start != self.support.end || samples.len() > self.capacity - self.samples.len() {
            return Err("noncontiguous or oversized Hann input");
        }
        for chunk in samples.chunks(256) {
            if chunk.iter().any(|x| !x.is_finite()) {
                return Err("Hann samples must be finite");
            }
            super::work::checkpoint().await;
        }
        super::p1_neon::check_hann_environment()?;
        for chunk in samples.chunks(256) {
            self.samples.extend_from_slice(chunk);
            super::work::checkpoint().await;
        }
        self.support.end += samples.len() as i64;
        Ok(())
    }

    #[cfg(test)]
    fn key(&self, start: i64) -> Key {
        Key::new(self.generation, start, self.support)
    }

    #[cfg(test)]
    fn block(&self, key: Key) -> Block {
        self.tables
            .block(&key.samples(|absolute| self.samples[(absolute - self.support.start) as usize]))
    }

    pub fn profile(
        &mut self,
        start: i64,
        length: usize,
        pad: bool,
    ) -> Result<Profile, &'static str> {
        super::work::complete(self.profile_work(start, length, pad))
    }

    pub async fn profile_work(
        &mut self,
        start: i64,
        length: usize,
        pad: bool,
    ) -> Result<Profile, &'static str> {
        let parent = super::work::stage();
        super::work::enter_stage(1).await;
        let result = self.profile_work_inner(start, length, pad).await;
        super::work::enter_stage(parent).await;
        result
    }
    async fn profile_work_inner(
        &mut self,
        start: i64,
        length: usize,
        pad: bool,
    ) -> Result<Profile, &'static str> {
        self.unpin();
        super::p1_neon::check_hann_environment()?;
        if length > MAX_SAMPLES {
            return Err("Hann read exceeds 16 s limit");
        }
        let support = Span::new(start, length)?;
        let padding = support.padding(self.support);
        if !pad && padding != (0, 0) {
            return Err("Hann read outside owned support");
        }
        let mut source = BankBlocks {
            generation: self.generation,
            support: self.support,
            samples: &self.samples,
            cache: &mut self.cache,
            limit: self.limit,
        };
        profile_work(&self.tables, &mut source, start, length, padding).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A profile dropped mid-read leaves its blocks pinned; the bank's next
    /// profile or clear releases them, so eviction and clearing still work.
    #[test]
    fn a_dropped_profile_leaves_no_block_held() {
        use std::future::Future;
        let audio: Vec<_> = (0..48_000).map(|i| (i as f32 * 0.1).sin()).collect();
        let mut bank = HannBank::new(0, audio.len(), 0).unwrap();
        bank.push(0, &audio).unwrap();
        let expected = bank.profile(0, audio.len(), false).unwrap();
        {
            let mut read = std::pin::pin!(bank.profile_work(0, audio.len(), false));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            for _ in 0..100 {
                assert!(read.as_mut().poll(&mut cx).is_pending());
            }
        }
        assert!(bank.pinned() > 0);
        let again = bank.profile(0, audio.len(), false).unwrap();
        assert_eq!(bank.pinned(), 0);
        assert_eq!(again.p1, expected.p1);
        {
            let mut read = std::pin::pin!(bank.profile_work(0, audio.len(), false));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            for _ in 0..100 {
                assert!(read.as_mut().poll(&mut cx).is_pending());
            }
        }
        super::super::work::complete(bank.clear_cache_work());
        assert_eq!(bank.pinned(), 0);
        assert_eq!(bank.cache.free.len(), bank.cache.slab.len());
        assert_eq!(bank.profile(0, audio.len(), false).unwrap().p1, expected.p1);
    }

    #[test]
    fn live_profile_omits_only_diagnostic_magnitudes() {
        let audio: Vec<_> = (0..12000).map(|i| (i as f32 * 0.1).sin()).collect();
        let mut bank = HannBank::new(0, audio.len(), 0).unwrap();
        bank.push(0, &audio).unwrap();
        let expected = bank.profile(0, audio.len(), false).unwrap();
        let _scope = super::super::work::LiveScope::enter();
        let actual =
            super::super::work::complete(bank.profile_work(0, audio.len(), false)).unwrap();
        assert_eq!(actual.p1, expected.p1);
        assert_eq!(actual.wide, expected.wide);
        assert_eq!(actual.centres, expected.centres);
        assert!(actual.magnitudes.is_empty());
        assert!(!expected.magnitudes.is_empty());
    }

    #[test]
    fn centred_basis_preserves_rectangular_sidebands() {
        let audio: [f32; HOP] = std::array::from_fn(|n| (((n * 29 + 7) % 53) as f32 - 26.0) / 32.0);
        let mut bank = HannBank::new(-17, HOP, 1).unwrap();
        bank.push(-17, &audio).unwrap();
        let block = bank.block(bank.key(-17));
        let bound = 128.0 * f64::EPSILON * audio.iter().map(|x| (*x as f64).abs()).sum::<f64>();
        for (bin, [a, cosine, sine]) in block.iter().enumerate() {
            let centred = [
                [2.0 * a[0], 2.0 * a[1]],
                [2.0 * (cosine[0] + sine[1]), 2.0 * (cosine[1] - sine[0])],
                [2.0 * (cosine[0] - sine[1]), 2.0 * (cosine[1] + sine[0])],
            ];
            for side in 0..3 {
                let [c, s] = centred_oscillator(bin + 7, side, (HOP - 1) as i64);
                let [re, im] = centred[side];
                let actual = [re * c - im * s, re * s + im * c];
                let mut expected = [0.0; 2];
                for (n, sample) in audio.iter().enumerate() {
                    let [c, s] = centred_oscillator(bin + 7, side, 2 * n as i64);
                    expected[0] += *sample as f64 * c;
                    expected[1] += *sample as f64 * s;
                }
                for component in 0..2 {
                    assert!((actual[component] - expected[component]).abs() <= bound);
                }
            }
        }
    }

    #[test]
    fn rational_local_phase_and_support_limits() {
        for bin in 7..52 {
            assert_eq!(centred_oscillator(bin, 0, 0), [1.0, -0.0]);
            assert_eq!(centred_oscillator(bin, 0, 1920), [1.0, -0.0]);
        }
        assert!(HannBank::new(0, MAX_SAMPLES + 1, 1).is_err());
        assert!(HannBank::new(i64::MAX, 1, 1).is_err());
        for origin in [i64::MIN, i64::MAX - 6000] {
            let mut bank = HannBank::new(origin, 6000, 1).unwrap();
            assert!(bank.push(origin, &[f32::NAN]).is_err());
            assert!(bank.samples.is_empty());
            bank.push(origin, &[0.0; 6000]).unwrap();
            let profile = bank.profile(origin, 6000, false).unwrap();
            assert_eq!(profile.p1.len(), 105);
            assert!(profile.p1.iter().all(|x| *x == 0.0));
            assert!(bank.reset(i64::MAX, 2).is_err());
            assert_eq!(bank.support.start, origin);
            assert_eq!(bank.generation, 1);
        }
    }
}

#[cfg(test)]
mod small_tests {
    use super::*;
    #[test]
    fn short_impulse_profile() {
        let mut samples = [0.0; 3841];
        samples[480] = 1.0;
        let mut bank = HannBank::new(0, samples.len(), 0).unwrap();
        bank.push(0, &samples).unwrap();
        let p = bank.profile(0, samples.len(), false).unwrap();
        assert_eq!(p.p1.len(), 61);
        assert_eq!(p.centres[0], 0.01);
        let magnitude = p.magnitudes[0][0];
        let expected = 0.5 - 0.5 * (std::f64::consts::TAU * 480.0 / 959.0).cos();
        assert!((magnitude - expected).abs() < 1e-12);
        assert!(
            p.magnitudes[0]
                .iter()
                .all(|v| (v - magnitude).abs() < 1e-12)
        );
        assert!(p.magnitudes[11..].iter().flatten().all(|v| *v == 0.0));
    }
}

#[cfg(test)]
impl HannBank {
    pub(super) fn test_empty(&self) -> (bool, bool) {
        (self.samples.is_empty(), self.cache.index.is_empty())
    }

    fn pinned(&self) -> u32 {
        self.cache.pins.iter().sum()
    }
}
