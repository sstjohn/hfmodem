// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use super::coordinates::{Frequency, Span};
use super::work::{Lease, lease, leased};

pub const STAGE: &str = "RX_STAGE:p1.front_end:v1";
pub const MAX_SAMPLES: usize = 16 * 48000;
pub type Pair = [[f32; 2]; 2];
pub(crate) const ZERO: Pair = [[0.0; 2]; 2];

#[repr(C)]
pub struct PushState {
    pub endpoint: Pair,
    pub endpoint_correction: Pair,
    pub prefix: Pair,
    pub prefix_correction: Pair,
}

const CLEAR: PushState = PushState {
    endpoint: ZERO,
    endpoint_correction: ZERO,
    prefix: ZERO,
    prefix_correction: ZERO,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    Scalar,
    Neon,
}

impl Arithmetic {
    pub fn from_id(id: &str) -> Result<Self, &'static str> {
        match id {
            "p1-f32-scalar-h64-v1" | super::identity::PLAIN | super::identity::LIVE => {
                Ok(Self::Scalar)
            }
            "p1-f32-neon-h64-v1" if super::p1_neon::available() => Ok(Self::Neon),
            "p1-f32-neon-h64-v1" => Err("NEON unavailable on this target"),
            _ => Err("unknown or reserved arithmetic identity"),
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::Scalar => "p1-f32-scalar-h64-v1",
            Self::Neon => "p1-f32-neon-h64-v1",
        }
    }
}

use super::p1_neon::{scalar_add as add, scalar_mul as mul, scalar_sub as sub};

fn accumulate<const NEON: bool>(sum: &mut Pair, correction: &mut Pair, value: Pair) {
    if NEON {
        super::p1_neon::accumulate(sum, correction, value);
    } else {
        for t in 0..2 {
            for c in 0..2 {
                let next = add(sum[t][c], value[t][c]);
                let part = sub(next, sum[t][c]);
                correction[t][c] = add(
                    correction[t][c],
                    add(sub(sum[t][c], sub(next, part)), sub(value[t][c], part)),
                );
                sum[t][c] = next;
            }
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub enum Readout {
    All,
    Magnitudes,
    Powers,
    MagnitudesAndPowers,
}

pub struct Series {
    pub support: Span,
    pub padding: (usize, usize),
    pub sums: Lease<Pair>,
    pub magnitudes: Lease<[f32; 2]>,
    pub powers: Lease<[f32; 2]>,
}

struct Oscillator {
    frequency: Frequency,
    table: Lease<[f32; 2]>,
}

impl Oscillator {
    async fn new_work(frequency: Frequency) -> Self {
        let table = super::work::collect(
            (0..frequency.period().unwrap_or(0)).map(|k| frequency.oscillator(k as i64)),
        )
        .await;
        Self { frequency, table }
    }

    fn at(&self, sample: i64) -> [f32; 2] {
        if self.table.is_empty() {
            self.frequency.oscillator(sample)
        } else {
            self.table[sample.rem_euclid(self.table.len() as i64) as usize]
        }
    }
}

/// Where a push writes: an endpoint per sample, and a prefix with its
/// correction at each multiple of 8. Positions are absolute samples.
pub(crate) trait Store {
    /// Slots for `count` endpoints from `position`, inside one 8-sample group.
    fn endpoints(&mut self, position: i64, count: usize) -> &mut [Pair];
    /// The prefix and correction slots for `position`, a multiple of 8.
    fn prefix(&mut self, position: i64) -> (&mut Pair, &mut Pair);
}

/// What a window sum reads: the support, the prefix and correction at a
/// multiple of 8, and the endpoint stored for one sample.
pub(crate) trait Prefixes {
    fn support(&self) -> Span;
    fn block(&self, position: i64) -> &Pair;
    fn correction(&self, position: i64) -> &Pair;
    fn endpoint(&self, sample: i64) -> &Pair;

    fn endpoint_at(&self, position: i64) -> Pair {
        if position == self.support().start || position.rem_euclid(8) == 0 {
            ZERO
        } else {
            *self.endpoint(position - 1)
        }
    }
}

/// The push arithmetic and its oscillators, apart from where it stores.
pub(crate) struct ToneCore {
    arithmetic: Arithmetic,
    oscillators: [Oscillator; 2],
    state: PushState,
}

impl ToneCore {
    /// The caller has checked the arithmetic and the FP environment.
    pub(crate) async fn new_work(frequencies: [Frequency; 2], arithmetic: Arithmetic) -> Self {
        Self {
            arithmetic,
            oscillators: [
                Oscillator::new_work(frequencies[0]).await,
                Oscillator::new_work(frequencies[1]).await,
            ],
            state: CLEAR,
        }
    }

    pub(crate) fn arithmetic(&self) -> Arithmetic {
        self.arithmetic
    }

    pub(crate) fn oscillator_bytes(&self) -> usize {
        self.oscillators
            .iter()
            .map(|o| o.table.capacity() * size_of::<[f32; 2]>())
            .sum()
    }

    /// Pushes samples that passed [`check_samples_work`] and start at `*end`.
    pub(crate) fn push<S: Store>(&mut self, store: &mut S, end: &mut i64, samples: &[f32]) {
        match self.arithmetic {
            Arithmetic::Scalar => self.push_inner::<false, S>(store, end, samples),
            Arithmetic::Neon => self.push_neon(store, end, samples),
        }
    }

    fn push_neon<S: Store>(&mut self, store: &mut S, end: &mut i64, mut samples: &[f32]) {
        let mut fallback = [[[0.0; 2]; 8]; 2];
        let mut offsets = self.oscillators.each_ref().map(|o| {
            if o.table.is_empty() {
                0
            } else {
                end.rem_euclid(o.table.len() as i64) as usize
            }
        });
        while !samples.is_empty() {
            let position = *end;
            let phase = position.rem_euclid(8) as usize;
            if phase == 0 {
                self.state.endpoint = ZERO;
                self.state.endpoint_correction = ZERO;
            }
            if position.rem_euclid(4096) == 0 {
                self.state.prefix = ZERO;
                self.state.prefix_correction = ZERO;
            }
            let mut count = samples.len().min(8 - phase);
            for (o, offset) in self.oscillators.iter().zip(offsets) {
                if !o.table.is_empty() {
                    count = count.min(o.table.len() - offset);
                }
            }
            for (o, values) in self.oscillators.iter().zip(&mut fallback) {
                if o.table.is_empty() {
                    for (i, r) in values[..count].iter_mut().enumerate() {
                        *r = o.at(position + i as i64);
                    }
                }
            }
            let rotations = std::array::from_fn(|t| {
                let o = &self.oscillators[t];
                if o.table.is_empty() {
                    &fallback[t][..count]
                } else {
                    &o.table[offsets[t]..offsets[t] + count]
                }
            });
            let (mut prefix, mut correction) = (ZERO, ZERO);
            let complete = phase + count == 8;
            super::p1_neon::push_run(
                &mut self.state,
                &samples[..count],
                rotations,
                store.endpoints(position, count),
                complete.then_some((&mut prefix, &mut correction)),
            );
            if complete {
                let (p, c) = store.prefix(position + count as i64);
                (*p, *c) = (prefix, correction);
            }
            *end += count as i64;
            samples = &samples[count..];
            for (o, offset) in self.oscillators.iter().zip(&mut offsets) {
                if !o.table.is_empty() {
                    *offset += count;
                    if *offset == o.table.len() {
                        *offset = 0;
                    }
                }
            }
        }
    }

    fn push_inner<const NEON: bool, S: Store>(
        &mut self,
        store: &mut S,
        end: &mut i64,
        samples: &[f32],
    ) {
        // The sums and position stay in locals for the loop: kept in the
        // core, they round-trip through memory each sample, which costs a
        // store-to-load forwarding stall wherever the compiler pairs the stores.
        let mut state = std::mem::replace(&mut self.state, CLEAR);
        let mut position = *end;
        for &sample in samples {
            if position.rem_euclid(8) == 0 {
                state.endpoint = ZERO;
                state.endpoint_correction = ZERO;
            }
            if position.rem_euclid(4096) == 0 {
                state.prefix = ZERO;
                state.prefix_correction = ZERO;
            }
            let rotations = self.oscillators.each_ref().map(|o| o.at(position));
            if NEON {
                super::p1_neon::mix(
                    &mut state.endpoint,
                    &mut state.endpoint_correction,
                    sample,
                    rotations,
                );
            } else {
                let mixed = rotations.map(|r| r.map(|v| mul(sample, v)));
                accumulate::<false>(&mut state.endpoint, &mut state.endpoint_correction, mixed);
            }
            store.endpoints(position, 1)[0] = state.endpoint;
            position += 1;
            if position.rem_euclid(8) == 0 {
                accumulate::<NEON>(
                    &mut state.prefix,
                    &mut state.prefix_correction,
                    state.endpoint,
                );
                if NEON {
                    state.prefix_correction =
                        super::p1_neon::add(state.prefix_correction, state.endpoint_correction);
                } else {
                    for t in 0..2 {
                        for c in 0..2 {
                            state.prefix_correction[t][c] = add(
                                state.prefix_correction[t][c],
                                state.endpoint_correction[t][c],
                            );
                        }
                    }
                }
                let (p, c) = store.prefix(position);
                (*p, *c) = (state.prefix, state.prefix_correction);
            }
        }
        *end = position;
        self.state = state;
    }
}

/// A bank's own vectors, growing from its support start.
struct Owned {
    start: i64,
    endpoints: Lease<Pair>,
    blocks: Lease<Pair>,
    corrections: Lease<Pair>,
}

impl Store for Owned {
    fn endpoints(&mut self, position: i64, count: usize) -> &mut [Pair] {
        let at = (position - self.start) as usize;
        self.endpoints.resize(at + count, ZERO);
        &mut self.endpoints[at..]
    }

    fn prefix(&mut self, _: i64) -> (&mut Pair, &mut Pair) {
        self.blocks.push(ZERO);
        self.corrections.push(ZERO);
        (
            self.blocks.last_mut().unwrap(),
            self.corrections.last_mut().unwrap(),
        )
    }
}

pub struct ToneBank {
    core: ToneCore,
    support: Span,
    capacity: usize,
    store: Owned,
}

impl Prefixes for ToneBank {
    fn support(&self) -> Span {
        self.support
    }

    fn block(&self, position: i64) -> &Pair {
        &self.store.blocks[self.prefix_index(position)]
    }

    fn correction(&self, position: i64) -> &Pair {
        &self.store.corrections[self.prefix_index(position)]
    }

    fn endpoint(&self, sample: i64) -> &Pair {
        &self.store.endpoints[(sample - self.support.start) as usize]
    }
}

impl ToneBank {
    #[allow(dead_code)]
    pub fn new(
        start: i64,
        capacity: usize,
        frequencies: [Frequency; 2],
    ) -> Result<Self, &'static str> {
        Self::with_arithmetic(start, capacity, frequencies, Arithmetic::Scalar)
    }

    pub fn with_arithmetic(
        start: i64,
        capacity: usize,
        frequencies: [Frequency; 2],
        arithmetic: Arithmetic,
    ) -> Result<Self, &'static str> {
        super::work::complete(Self::with_arithmetic_work(
            start,
            capacity,
            frequencies,
            arithmetic,
        ))
    }

    pub async fn with_arithmetic_work(
        start: i64,
        capacity: usize,
        frequencies: [Frequency; 2],
        arithmetic: Arithmetic,
    ) -> Result<Self, &'static str> {
        Arithmetic::from_id(arithmetic.id())?;
        super::p1_neon::check_environment()?;
        if capacity > MAX_SAMPLES {
            return Err("tone history exceeds 16 s limit");
        }
        Span::new(start, capacity)?;
        let prefixes = (capacity + 7) / 8 + 1;
        let mut blocks = lease(prefixes);
        blocks.push(ZERO);
        let mut corrections = lease(prefixes);
        corrections.push(ZERO);
        Ok(Self {
            core: ToneCore::new_work(frequencies, arithmetic).await,
            support: Span::new(start, 0)?,
            capacity,
            store: Owned {
                start,
                endpoints: lease(capacity),
                blocks,
                corrections,
            },
        })
    }

    pub fn arithmetic(&self) -> Arithmetic {
        self.core.arithmetic
    }

    pub fn len(&self) -> usize {
        self.store.endpoints.len()
    }

    pub fn support(&self) -> Span {
        self.support
    }

    pub fn allocated_bytes(&self) -> usize {
        (self.store.endpoints.capacity()
            + self.store.blocks.capacity()
            + self.store.corrections.capacity())
            * size_of::<Pair>()
            + self.core.oscillator_bytes()
    }

    pub fn push(&mut self, start: i64, samples: &[f32]) -> Result<(), &'static str> {
        super::work::complete(self.push_work(start, samples))
    }

    pub async fn push_work(&mut self, start: i64, samples: &[f32]) -> Result<(), &'static str> {
        let parent = super::work::stage();
        super::work::enter_stage(0).await;
        let result = self.push_work_inner(start, samples).await;
        super::work::enter_stage(parent).await;
        result
    }
    async fn push_work_inner(&mut self, start: i64, samples: &[f32]) -> Result<(), &'static str> {
        if start != self.support.end || samples.len() > self.capacity - self.len() {
            return Err("noncontiguous or oversized tone input");
        }
        check_samples_work(samples).await?;
        for chunk in samples.chunks(256) {
            self.core
                .push(&mut self.store, &mut self.support.end, chunk);
            super::work::checkpoint().await;
        }
        Ok(())
    }

    #[cfg(test)]
    fn push_inner<const NEON: bool>(&mut self, samples: &[f32]) {
        self.core
            .push_inner::<NEON, _>(&mut self.store, &mut self.support.end, samples);
    }

    fn prefix_index(&self, position: i64) -> usize {
        (position.div_euclid(8) - self.support.start.div_euclid(8)) as usize
    }

    pub fn read(
        &self,
        start: i64,
        length: usize,
        sps: usize,
        pad: bool,
    ) -> Result<Series, &'static str> {
        super::work::complete(self.read_work(start, length, sps, pad))
    }

    pub async fn read_work(
        &self,
        start: i64,
        length: usize,
        sps: usize,
        pad: bool,
    ) -> Result<Series, &'static str> {
        self.read_variant_work(start, length, sps, pad, Readout::All)
            .await
    }

    pub fn read_variant(
        &self,
        start: i64,
        length: usize,
        sps: usize,
        pad: bool,
        readout: Readout,
    ) -> Result<Series, &'static str> {
        super::work::complete(self.read_variant_work(start, length, sps, pad, readout))
    }

    pub async fn read_variant_work(
        &self,
        start: i64,
        length: usize,
        sps: usize,
        pad: bool,
        readout: Readout,
    ) -> Result<Series, &'static str> {
        let parent = super::work::stage();
        super::work::enter_stage(0).await;
        let result = self
            .read_variant_work_inner(start, length, sps, pad, readout)
            .await;
        super::work::enter_stage(parent).await;
        result
    }
    async fn read_variant_work_inner(
        &self,
        start: i64,
        length: usize,
        sps: usize,
        pad: bool,
        readout: Readout,
    ) -> Result<Series, &'static str> {
        let support = check_read(start, length, sps)?;
        let padding = support.padding(self.support);
        if !pad && padding != (0, 0) {
            return Err("read outside prepared support");
        }
        match self.core.arithmetic {
            Arithmetic::Scalar => {
                read_windows_work::<false, _>(self, support, padding, sps, readout).await
            }
            Arithmetic::Neon => {
                super::p1_neon::check_environment()?;
                let mut out = series(support, padding, sps, readout);
                super::work::checkpoint().await;
                let n = length.saturating_add(1).saturating_sub(sps);
                for offset in (0..n).step_by(64) {
                    let count = 64.min(n - offset);
                    let block = Span::new(start + offset as i64, count + sps - 1)?;
                    let mut part = self.read_neon(block, padding, sps, readout);
                    out.sums.append(&mut part.sums);
                    out.magnitudes.append(&mut part.magnitudes);
                    out.powers.append(&mut part.powers);
                    super::work::checkpoint().await;
                }
                Ok(out)
            }
        }
    }

    fn read_neon(
        &self,
        support: Span,
        padding: (usize, usize),
        sps: usize,
        readout: Readout,
    ) -> Series {
        let length = (support.end - support.start) as usize;
        let n = if length < sps { 0 } else { length - sps + 1 };
        let all = matches!(readout, Readout::All);
        let magnitude = !matches!(readout, Readout::Powers);
        let power = !matches!(readout, Readout::Magnitudes);
        let mut sums = lease(if all { n } else { 0 });
        let mut powers = lease(n);
        let mut i = 0;
        while i < n {
            let lo = support.start + i as i64;
            let hi = lo + sps as i64;
            if lo <= self.support.start || hi > self.support.end {
                let sum = sum::<true, _>(self, lo, hi);
                if all {
                    sums.push(sum);
                }
                powers.push(super::p1_neon::power(sum));
                i += 1;
                continue;
            }
            let phase = lo.rem_euclid(8) as usize;
            let count = if hi.rem_euclid(4096) == 0 {
                1
            } else {
                (8 - phase)
                    .min(n - i)
                    .min((self.support.end - hi + 1) as usize)
            };
            let (prefixes, crosses) = window_prefixes(self, lo, hi);
            let a = (lo - self.support.start - 1) as usize;
            let b = (hi - self.support.start - 1) as usize;
            let sum_start = sums.len();
            let power_start = powers.len();
            if all {
                sums.resize(sum_start + count, ZERO);
            }
            powers.resize(power_start + count, [0.0; 2]);
            super::p1_neon::read_run(
                prefixes,
                crosses,
                &self.store.endpoints[a..a + count],
                &self.store.endpoints[b..b + count],
                phase == 0,
                &mut sums[sum_start..],
                &mut powers[power_start..],
            );
            i += count;
        }
        let magnitudes = if magnitude && !power {
            for pair in &mut powers {
                *pair = pair.map(f32::sqrt);
            }
            std::mem::take(&mut powers)
        } else if magnitude {
            leased(powers.iter().map(|p| p.map(f32::sqrt)))
        } else {
            Lease::default()
        };
        Series {
            support,
            padding,
            sums,
            magnitudes,
            powers,
        }
    }

    #[cfg(test)]
    fn read_inner<const NEON: bool>(
        &self,
        support: Span,
        padding: (usize, usize),
        sps: usize,
        readout: Readout,
    ) -> Series {
        read_windows::<NEON, _>(self, support, padding, sps, readout)
    }
}

pub(crate) fn check_read(start: i64, length: usize, sps: usize) -> Result<Span, &'static str> {
    if !matches!(sps, 240 | 480) || length > MAX_SAMPLES {
        return Err("expected 240/480-sample windows and at most 16 s per read");
    }
    Span::new(start, length)
}

/// What a push checks before any sample enters the arithmetic.
pub(crate) async fn check_samples_work(samples: &[f32]) -> Result<(), &'static str> {
    for chunk in samples.chunks(256) {
        if chunk.iter().any(|x| !x.is_finite() || x.abs() > 1.0e10) {
            return Err("tone samples must be finite with abs <= 1e10");
        }
        super::work::checkpoint().await;
    }
    super::p1_neon::check_environment()
}

#[inline(always)]
fn window_prefixes<P: Prefixes>(bank: &P, lo: i64, hi: i64) -> ([&Pair; 6], bool) {
    let left = if lo.rem_euclid(4096) < 8 {
        &ZERO
    } else {
        bank.block(lo)
    };
    let right = if (1..8).contains(&hi.rem_euclid(4096)) {
        &ZERO
    } else {
        bank.block(hi)
    };
    let left_c = if lo.rem_euclid(4096) < 8 {
        &ZERO
    } else {
        bank.correction(lo)
    };
    let right_c = if (1..8).contains(&hi.rem_euclid(4096)) {
        &ZERO
    } else {
        bank.correction(hi)
    };
    let crosses = lo.div_euclid(4096) != (hi - 1).div_euclid(4096);
    let boundary = if crosses {
        bank.block((hi - 1).div_euclid(4096) * 4096)
    } else {
        &ZERO
    };
    let boundary_c = if crosses {
        bank.correction((hi - 1).div_euclid(4096) * 4096)
    } else {
        &ZERO
    };
    (
        [left, right, left_c, right_c, boundary, boundary_c],
        crosses,
    )
}

fn sum<const NEON: bool, P: Prefixes>(bank: &P, start: i64, end: i64) -> Pair {
    let support = bank.support();
    let lo = start.max(support.start);
    let hi = end.min(support.end);
    if lo >= hi {
        return ZERO;
    }
    let (prefixes, crosses) = window_prefixes(bank, lo, hi);
    let [left, right, left_c, right_c, boundary, boundary_c] = prefixes.map(|p| *p);
    let a = bank.endpoint_at(lo);
    let b = bank.endpoint_at(hi);
    if NEON {
        return super::p1_neon::difference(
            left, right, left_c, right_c, boundary, boundary_c, a, b, crosses,
        );
    }
    let mut middle = ZERO;
    let mut correction = ZERO;
    let first = if crosses { boundary } else { right };
    let delta = std::array::from_fn(|t| std::array::from_fn(|c| sub(first[t][c], left[t][c])));
    accumulate::<false>(&mut middle, &mut correction, delta);
    if crosses {
        accumulate::<false>(&mut middle, &mut correction, right);
    }
    for t in 0..2 {
        for c in 0..2 {
            middle[t][c] = add(
                middle[t][c],
                add(
                    add(sub(boundary_c[t][c], left_c[t][c]), right_c[t][c]),
                    correction[t][c],
                ),
            );
            middle[t][c] = add(sub(middle[t][c], a[t][c]), b[t][c]);
        }
    }
    middle
}

/// Appending a bounded block must never copy the accumulated series.
fn series(support: Span, padding: (usize, usize), sps: usize, readout: Readout) -> Series {
    let n = ((support.end - support.start) as usize)
        .saturating_add(1)
        .saturating_sub(sps);
    let reserve = |keep: bool| if keep { n } else { 0 };
    Series {
        support,
        padding,
        sums: lease(reserve(matches!(readout, Readout::All))),
        magnitudes: lease(reserve(!matches!(readout, Readout::Powers))),
        powers: lease(reserve(!matches!(readout, Readout::Magnitudes))),
    }
}

/// Every window of `support` through the per-window sum: the scalar read, and
/// for NEON the arithmetic its runs reproduce bit for bit.
pub(crate) async fn read_windows_work<const NEON: bool, P: Prefixes>(
    bank: &P,
    support: Span,
    padding: (usize, usize),
    sps: usize,
    readout: Readout,
) -> Result<Series, &'static str> {
    read_blocks_work(support, padding, sps, readout, |block, out| {
        read_windows_into::<NEON, _>(bank, block, sps, readout, out)
    })
    .await
}

/// Every window of `support`, `read` 64 at a time: each call appends the
/// windows of one block synchronously, so whatever it borrows ends there.
pub(crate) async fn read_blocks_work(
    support: Span,
    padding: (usize, usize),
    sps: usize,
    readout: Readout,
    mut read: impl FnMut(Span, &mut Series),
) -> Result<Series, &'static str> {
    super::p1_neon::check_environment()?;
    let mut out = series(support, padding, sps, readout);
    super::work::checkpoint().await;
    let n = ((support.end - support.start) as usize)
        .saturating_add(1)
        .saturating_sub(sps);
    for offset in (0..n).step_by(64) {
        let count = 64.min(n - offset);
        let block = Span::new(support.start + offset as i64, count + sps - 1)?;
        read(block, &mut out);
        super::work::checkpoint().await;
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn read_windows<const NEON: bool, P: Prefixes>(
    bank: &P,
    support: Span,
    padding: (usize, usize),
    sps: usize,
    readout: Readout,
) -> Series {
    let mut out = series(support, padding, sps, readout);
    read_windows_into::<NEON, _>(bank, support, sps, readout, &mut out);
    out
}

/// Appends every window of `support` to `out`, the scalar read and for NEON
/// the arithmetic its runs reproduce bit for bit.
pub(crate) fn read_windows_into<const NEON: bool, P: Prefixes>(
    bank: &P,
    support: Span,
    sps: usize,
    readout: Readout,
    out: &mut Series,
) {
    let length = (support.end - support.start) as usize;
    let start = support.start;
    let n = if length < sps { 0 } else { length - sps + 1 };
    let all = matches!(readout, Readout::All);
    let magnitude = !matches!(readout, Readout::Powers);
    let power = !matches!(readout, Readout::Magnitudes);
    for i in 0..n {
        let sum = sum::<NEON, _>(bank, start + i as i64, start + i as i64 + sps as i64);
        let squared = if NEON {
            super::p1_neon::power(sum)
        } else {
            sum.map(|[re, im]| add(mul(re, re), mul(im, im)))
        };
        if all {
            out.sums.push(sum);
        }
        if magnitude {
            out.magnitudes.push(squared.map(f32::sqrt));
        }
        if power {
            out.powers.push(squared);
        }
    }
}

/// Reads the 1400/1600 Hz pair from a stream-origin bank, for spans of one
/// request given in request-local samples.
pub trait StreamPair {
    /// The windows of `start..start + length` as a fresh bank at stream
    /// coordinates reads them, holding the request's samples inside `held`
    /// and zeros elsewhere.
    fn read(
        &mut self,
        start: i64,
        length: usize,
        held: (i64, i64),
        sps: usize,
        readout: Readout,
    ) -> impl Future<Output = Result<Series, &'static str>>;
}

/// The provider of a request-origin [`MarkSpace`], which reads no stream.
pub enum NoStream {}

impl StreamPair for NoStream {
    async fn read(
        &mut self,
        _: i64,
        _: usize,
        _: (i64, i64),
        _: usize,
        _: Readout,
    ) -> Result<Series, &'static str> {
        match *self {}
    }
}

/// Where a kernel's 1400/1600 Hz bank comes from: built over the kernel's own
/// samples, as N4026, or read from the stream-origin bank. `offset` is the
/// request-local sample of the kernel's sample 0.
pub struct MarkSpace<'a, P: StreamPair = NoStream> {
    arithmetic: Arithmetic,
    offset: i64,
    stream: Option<&'a mut P>,
}

impl MarkSpace<'_> {
    pub fn request(arithmetic: Arithmetic) -> Self {
        Self {
            arithmetic,
            offset: 0,
            stream: None,
        }
    }
}

impl<'a, P: StreamPair> MarkSpace<'a, P> {
    /// Reads `stream` when there is one, otherwise builds banks as `request`.
    pub fn new(arithmetic: Arithmetic, stream: Option<&'a mut P>) -> Self {
        Self {
            arithmetic,
            offset: 0,
            stream,
        }
    }

    pub fn arithmetic(&self) -> Arithmetic {
        self.arithmetic
    }

    /// The same source for a kernel whose sample 0 is this one's `offset`.
    pub fn at(&mut self, offset: usize) -> MarkSpace<'_, P> {
        MarkSpace {
            arithmetic: self.arithmetic,
            offset: self.offset + offset as i64,
            stream: match &mut self.stream {
                Some(s) => Some(&mut **s),
                None => None,
            },
        }
    }

    /// [`Self::bank_work`] for the 1400/1600 Hz pair; any other pair is a
    /// bank of the kernel's own, as N4026 builds it.
    pub async fn bank_for_work(
        &mut self,
        frequencies: [Frequency; 2],
        origin: i64,
        samples: &[f32],
        first: i64,
        held: std::ops::Range<usize>,
    ) -> Result<MarkSpaceBank<'_, P>, &'static str> {
        if frequencies == super::p1_connect::fixed_pair() {
            self.bank_work(origin, samples, first, held).await
        } else {
            Ok(MarkSpaceBank::Owned(
                owned_work(origin, samples, frequencies, self.arithmetic).await?,
            ))
        }
    }

    /// The bank N4026 builds at `origin` over `samples`, whose first sample is
    /// the kernel's sample `first`; only `samples[held]` are real capture.
    pub async fn bank_work(
        &mut self,
        origin: i64,
        samples: &[f32],
        first: i64,
        held: std::ops::Range<usize>,
    ) -> Result<MarkSpaceBank<'_, P>, &'static str> {
        let support = Span::new(origin, samples.len())?;
        Ok(match &mut self.stream {
            None => MarkSpaceBank::Owned(
                owned_work(
                    origin,
                    samples,
                    super::p1_connect::fixed_pair(),
                    self.arithmetic,
                )
                .await?,
            ),
            Some(stream) => {
                let shift = self.offset + first - origin;
                MarkSpaceBank::Stream {
                    stream: &mut **stream,
                    support,
                    shift,
                    held: (
                        origin + held.start as i64 + shift,
                        origin + held.end as i64 + shift,
                    ),
                }
            }
        })
    }
}

/// A bank of any pair over `samples` from `origin`, built as N4026 builds it.
pub async fn owned_work(
    origin: i64,
    samples: &[f32],
    frequencies: [Frequency; 2],
    arithmetic: Arithmetic,
) -> Result<ToneBank, &'static str> {
    let mut bank =
        ToneBank::with_arithmetic_work(origin, samples.len(), frequencies, arithmetic).await?;
    bank.push_work(origin, samples).await?;
    Ok(bank)
}

pub enum MarkSpaceBank<'a, P: StreamPair = NoStream> {
    Owned(ToneBank),
    /// Bank position `p` is request-local sample `p + shift`.
    Stream {
        stream: &'a mut P,
        support: Span,
        shift: i64,
        held: (i64, i64),
    },
}

impl<P: StreamPair> MarkSpaceBank<'_, P> {
    pub fn support(&self) -> Span {
        match self {
            Self::Owned(bank) => bank.support(),
            Self::Stream { support, .. } => *support,
        }
    }

    pub fn len(&self) -> usize {
        let s = self.support();
        (s.end - s.start) as usize
    }

    pub async fn read_work(
        &mut self,
        start: i64,
        length: usize,
        sps: usize,
        pad: bool,
        readout: Readout,
    ) -> Result<Series, &'static str> {
        match self {
            Self::Owned(bank) => {
                bank.read_variant_work(start, length, sps, pad, readout)
                    .await
            }
            Self::Stream {
                stream,
                support,
                shift,
                held,
            } => {
                let span = check_read(start, length, sps)?;
                let padding = span.padding(*support);
                if !pad && padding != (0, 0) {
                    return Err("read outside prepared support");
                }
                let mut series = stream
                    .read(start + *shift, length, *held, sps, readout)
                    .await?;
                series.support = span;
                series.padding = padding;
                super::work::checkpoint().await;
                Ok(series)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair_bits(p: &Pair) -> [[u32; 2]; 2] {
        p.map(|v| v.map(f32::to_bits))
    }

    #[test]
    fn neon_runs_match_per_sample_arithmetic() {
        if !super::super::p1_neon::available() {
            return;
        }
        let mut seed = 8101u32;
        let audio: Vec<f32> = (0..9103)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                match i % 7 {
                    0 => -0.0,
                    1 => f32::from_bits(seed & 0x807fffff),
                    2 => ((seed >> 8) as f32 / 8388608.0 - 1.0) * 1e10,
                    _ => (seed >> 8) as f32 / 8388608.0 - 1.0,
                }
            })
            .collect();
        for frequencies in [
            [
                Frequency::new(1400, 1).unwrap(),
                Frequency::new(1600, 1).unwrap(),
            ],
            [
                Frequency::new(9600, 1).unwrap(),
                Frequency::new(48000, 7).unwrap(),
            ],
            [
                Frequency::new(0, 1).unwrap(),
                Frequency::new(24000, 1).unwrap(),
            ],
            [
                Frequency::new(11201, 8).unwrap(),
                Frequency::new(1, 48001).unwrap(),
            ],
        ] {
            for residue in 0..8 {
                let origin = -4096 + residue;
                let mut bank =
                    ToneBank::with_arithmetic(origin, audio.len(), frequencies, Arithmetic::Neon)
                        .unwrap();
                let mut reference =
                    ToneBank::with_arithmetic(origin, audio.len(), frequencies, Arithmetic::Neon)
                        .unwrap();
                let mut offset = 0;
                for count in [0, 1, 2, 5, 7, 113, 3967, 0, 5008] {
                    bank.push(origin + offset as i64, &audio[offset..offset + count])
                        .unwrap();
                    reference.push_inner::<true>(&audio[offset..offset + count]);
                    offset += count;
                    for (actual, expected) in [
                        (&bank.store.endpoints, &reference.store.endpoints),
                        (&bank.store.blocks, &reference.store.blocks),
                        (&bank.store.corrections, &reference.store.corrections),
                    ] {
                        assert_eq!(
                            actual.iter().map(pair_bits).collect::<Vec<_>>(),
                            expected.iter().map(pair_bits).collect::<Vec<_>>()
                        );
                    }
                    assert_eq!(
                        pair_bits(&bank.core.state.endpoint),
                        pair_bits(&reference.core.state.endpoint)
                    );
                    assert_eq!(
                        pair_bits(&bank.core.state.endpoint_correction),
                        pair_bits(&reference.core.state.endpoint_correction)
                    );
                    assert_eq!(
                        pair_bits(&bank.core.state.prefix),
                        pair_bits(&reference.core.state.prefix)
                    );
                    assert_eq!(
                        pair_bits(&bank.core.state.prefix_correction),
                        pair_bits(&reference.core.state.prefix_correction)
                    );
                }
                assert_eq!(offset, audio.len());
                for sps in [240, 480] {
                    for (start, length) in [
                        (origin, audio.len()),
                        (origin - 19, audio.len() + 41),
                        (origin - 1000, 600),
                        (origin + 10000, 600),
                    ] {
                        let support = Span::new(start, length).unwrap();
                        let padding = support.padding(bank.support);
                        for readout in [Readout::All, Readout::Magnitudes, Readout::Powers] {
                            let actual = bank
                                .read_variant(start, length, sps, true, readout)
                                .unwrap();
                            let expected =
                                reference.read_inner::<true>(support, padding, sps, readout);
                            assert_eq!(
                                actual.sums.iter().map(pair_bits).collect::<Vec<_>>(),
                                expected.sums.iter().map(pair_bits).collect::<Vec<_>>()
                            );
                            for (a, b) in [
                                (&actual.magnitudes, &expected.magnitudes),
                                (&actual.powers, &expected.powers),
                            ] {
                                assert_eq!(
                                    a.iter().map(|p| p.map(f32::to_bits)).collect::<Vec<_>>(),
                                    b.iter().map(|p| p.map(f32::to_bits)).collect::<Vec<_>>()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn preallocated_series_match_unsplit_scalar_bits() {
        let f = [
            Frequency::new(1401, 1).unwrap(),
            Frequency::new(1599, 1).unwrap(),
        ];
        let mut bank = ToneBank::new(-3, 60000, f).unwrap();
        let audio: Vec<_> = (0..60000).map(|i| (i as f32 * 0.71).sin()).collect();
        bank.push(-3, &audio).unwrap();
        for sps in [240, 480] {
            for readout in [Readout::All, Readout::Magnitudes, Readout::Powers] {
                let support = Span::new(-19, 60041).unwrap();
                let padding = support.padding(bank.support);
                let expected = bank.read_inner::<false>(support, padding, sps, readout);
                let actual = bank.read_variant(-19, 60041, sps, true, readout).unwrap();
                assert_eq!(
                    actual.sums.iter().map(pair_bits).collect::<Vec<_>>(),
                    expected.sums.iter().map(pair_bits).collect::<Vec<_>>()
                );
                for (a, b) in [
                    (&actual.magnitudes, &expected.magnitudes),
                    (&actual.powers, &expected.powers),
                ] {
                    assert_eq!(a.capacity(), a.len());
                    assert_eq!(
                        a.iter().map(|v| v.map(f32::to_bits)).collect::<Vec<_>>(),
                        b.iter().map(|v| v.map(f32::to_bits)).collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn readout_variants_keep_arithmetic() {
        let f = Frequency::new(1400, 1).unwrap();
        for arithmetic in [Arithmetic::Scalar, Arithmetic::Neon] {
            if Arithmetic::from_id(arithmetic.id()).is_err() {
                continue;
            }
            let mut bank = ToneBank::with_arithmetic(-3, 9000, [f; 2], arithmetic).unwrap();
            bank.push(
                -3,
                &(0..9000)
                    .map(|i| (i as f32 * 0.71).sin())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            for sps in [240, 480] {
                let all = bank.read(-7, 9010, sps, true).unwrap();
                for mode in [Readout::Magnitudes, Readout::Powers] {
                    let selected = bank.read_variant(-7, 9010, sps, true, mode).unwrap();
                    assert!(selected.sums.is_empty());
                    let (actual, expected) = match mode {
                        Readout::Magnitudes => {
                            assert!(selected.powers.is_empty());
                            (selected.magnitudes, &all.magnitudes)
                        }
                        _ => {
                            assert!(selected.magnitudes.is_empty());
                            (selected.powers, &all.powers)
                        }
                    };
                    assert_eq!(
                        actual
                            .iter()
                            .map(|v| v.map(f32::to_bits))
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|v| v.map(f32::to_bits))
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn streaming_endpoints_and_rebases() {
        let f = Frequency::new(0, 1).unwrap();
        let mut bank = ToneBank::new(-3, 9000, [f; 2]).unwrap();
        for n in [1, 7, 4093, 4899] {
            bank.push(bank.support.end, &vec![1.0; n]).unwrap();
        }
        for sps in [240, 480] {
            let series = bank.read(-3, 9000, sps, false).unwrap();
            assert!(series.sums.iter().all(|p| *p == [[sps as f32, 0.0]; 2]));
        }
        let before = bank.len();
        assert!(bank.push(bank.support.end, &[f32::NAN]).is_err());
        assert_eq!(before, bank.len());
    }
}

#[cfg(test)]
mod small_tests {
    use super::*;
    #[test]
    fn split_push_read_bits() {
        let samples = [
            1.0, -0.25, 0.5, -0.75, 0.0, 0.125, 0.25, 0.5, -1.0, 0.75, 0.0,
        ];
        let pair = [
            Frequency::new(1400, 1).unwrap(),
            Frequency::new(1600, 1).unwrap(),
        ];
        let mut whole = ToneBank::new(-3, samples.len(), pair).unwrap();
        whole.push(-3, &samples).unwrap();
        for split in 0..=samples.len() {
            let mut pieces = ToneBank::new(-3, samples.len(), pair).unwrap();
            pieces.push(-3, &samples[..split]).unwrap();
            pieces.push(-3 + split as i64, &samples[split..]).unwrap();
            let a = whole.read(-3, 250, 240, true).unwrap();
            let b = pieces.read(-3, 250, 240, true).unwrap();
            assert_eq!(
                a.sums
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                b.sums
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                a.powers
                    .iter()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                b.powers
                    .iter()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                a.magnitudes
                    .iter()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                b.magnitudes
                    .iter()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
}
