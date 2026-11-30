// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use rustfft::{Fft, FftPlannerScalar, num_complex::Complex64};
use std::{cell::RefCell, sync::Arc};

use super::work::{Lease, lease};

pub const MAX_SAMPLES: usize = 768_000;

struct Plan {
    n: usize,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
    scratch: Vec<Complex64>,
}

pub const MAX_CACHED_SIZES: usize = 64;
pub const MAX_CACHED_POINTS: usize = 1_048_576;
pub const LIVE_CACHED_POINTS: usize = 262_144;
pub const LIVE_PLAN_POINTS: usize = 8192;
pub const LIVE_PLAN_BYTES: usize = LIVE_PLAN_POINTS * 512 + MAX_CACHED_SIZES * 4096;
pub const LIVE_STORE_BYTES: usize =
    (LIVE_CACHED_POINTS + LIVE_SCRATCH_POINTS) * size_of::<Complex64>() + LIVE_PLAN_BYTES;
pub const LIVE_SCRATCH_POINTS: usize = 8192;
pub const MAX_SCRATCH_POINTS: usize = 1_048_576;

struct Table {
    n: usize,
    chirp: bool,
    values: Arc<Vec<Complex64>>,
}

struct PlanStore {
    tables: Vec<Table>,
    plans: Vec<Plan>,
    planned_sizes: usize,
    hits: usize,
    points: usize,
    scratch_points: usize,
    limits: (usize, usize, usize),
}

impl Default for PlanStore {
    fn default() -> Self {
        Self {
            plans: Vec::with_capacity(MAX_CACHED_SIZES),
            tables: Vec::with_capacity(MAX_CACHED_SIZES),
            planned_sizes: 0,
            hits: 0,
            points: 0,
            scratch_points: 0,
            limits: (MAX_CACHED_SIZES, MAX_CACHED_POINTS, MAX_SCRATCH_POINTS),
        }
    }
}

impl PlanStore {
    fn evict(&mut self) {
        if !self.tables.is_empty() {
            let table = self.tables.remove(0);
            self.points -= table.values.len();
        } else {
            let plan = self.plans.remove(0);
            self.points -= plan.n;
            self.scratch_points -= plan.scratch.len();
        }
    }

    fn table(&mut self, n: usize, chirp: bool) -> Option<Arc<Vec<Complex64>>> {
        let i = self
            .tables
            .iter()
            .position(|t| t.n == n && t.chirp == chirp)?;
        let table = self.tables.remove(i);
        let values = Arc::clone(&table.values);
        self.tables.push(table);
        self.hits += 1;
        Some(values)
    }

    fn retain_table(&mut self, n: usize, chirp: bool, values: Arc<Vec<Complex64>>) {
        if values.len() > self.limits.1 {
            return;
        }
        while self.points + values.len() > self.limits.1
            || self.tables.len() + self.plans.len() >= self.limits.0
        {
            self.evict();
        }
        self.points += values.len();
        self.tables.push(Table { n, chirp, values });
    }

    fn transform(&mut self, values: &mut [Complex64], inverse: bool) {
        let n = values.len();
        let mut plan = if let Some(i) = self.plans.iter().position(|p| p.n == n) {
            self.hits += 1;
            let plan = self.plans.remove(i);
            self.points -= plan.n;
            self.scratch_points -= plan.scratch.len();
            plan
        } else {
            let mut planner = FftPlannerScalar::new();
            let forward = planner.plan_fft_forward(n);
            let inverse = planner.plan_fft_inverse(n);
            let scratch = vec![
                Complex64::default();
                forward
                    .get_inplace_scratch_len()
                    .max(inverse.get_inplace_scratch_len())
            ];
            self.planned_sizes += 1;
            Plan {
                n,
                forward,
                inverse,
                scratch,
            }
        };
        let fft = if inverse {
            &plan.inverse
        } else {
            &plan.forward
        };
        fft.process_with_scratch(values, &mut plan.scratch);
        if n > self.limits.1
            || plan.scratch.len() > self.limits.2
            || (self.limits.1 == LIVE_CACHED_POINTS && n > LIVE_PLAN_POINTS)
        {
            return;
        }
        while self.plans.len() + self.tables.len() >= self.limits.0
            || self.points + n > self.limits.1
            || self.scratch_points + plan.scratch.len() > self.limits.2
            || (self.limits.1 == LIVE_CACHED_POINTS
                && self.plans.iter().map(|p| p.n).sum::<usize>() + n > LIVE_PLAN_POINTS)
        {
            self.evict();
        }
        self.points += n;
        self.scratch_points += plan.scratch.len();
        self.plans.push(plan);
    }
}

thread_local! {
    static PLANS: RefCell<PlanStore> = RefCell::new(PlanStore::default());
}

#[derive(Default)]
pub struct FftCache;

impl FftCache {
    pub fn transform(&mut self, values: &mut [Complex64], inverse: bool) {
        PLANS.with_borrow_mut(|store| store.transform(values, inverse));
    }

    pub fn legacy_transform_work<'a>(
        &'a mut self,
        values: &'a mut [Complex64],
        inverse: bool,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>> {
        Box::pin(async move {
            let n = values.len();
            if n <= 256 {
                self.transform(values, inverse);
                super::work::checkpoint().await;
                return;
            }
            let radix = (2..).take_while(|p| p * p <= n).find(|p| n % p == 0);
            let sign = if inverse { 1.0 } else { -1.0 };
            if let Some(radix) = radix {
                let width = n / radix;
                let mut transposed = Vec::with_capacity(n);
                for r in 0..radix {
                    for k in 0..width {
                        transposed.push(values[r + k * radix]);
                        if k % 256 == 255 {
                            super::work::checkpoint().await;
                        }
                    }
                }
                for chunk in transposed.chunks_mut(width) {
                    self.legacy_transform_work(chunk, inverse).await;
                }
                let mut column = vec![Complex64::default(); radix];
                for k in 0..width {
                    for r in 0..radix {
                        let angle = sign * std::f64::consts::TAU * ((r * k) as f64 / n as f64);
                        column[r] = transposed[r * width + k] * Complex64::from_polar(1.0, angle);
                    }
                    if radix <= 256 {
                        self.transform(&mut column, inverse);
                    } else {
                        self.legacy_transform_work(&mut column, inverse).await;
                    }
                    for r in 0..radix {
                        values[k + r * width] = column[r];
                    }
                    if k % 16 == 15 {
                        super::work::checkpoint().await;
                    }
                }
            } else {
                let length = (2 * n - 1).next_power_of_two();
                let mut a = Vec::with_capacity(length);
                let mut b = Vec::with_capacity(length);
                let mut chirp = Vec::with_capacity(n);
                for i in 0..n {
                    let angle = sign
                        * std::f64::consts::PI
                        * ((i as u64 * i as u64 % (2 * n) as u64) as f64 / n as f64);
                    let rotation = Complex64::from_polar(1.0, angle);
                    chirp.push(rotation);
                    a.push(values[i] * rotation);
                    b.push(rotation.conj());
                    if i % 256 == 255 {
                        super::work::checkpoint().await;
                    }
                }
                for i in n..length {
                    a.push(Complex64::default());
                    b.push(if i > length - n {
                        chirp[length - i].conj()
                    } else {
                        Complex64::default()
                    });
                    if i % 256 == 255 {
                        super::work::checkpoint().await;
                    }
                }
                self.legacy_transform_work(&mut a, false).await;
                self.legacy_transform_work(&mut b, false).await;
                for i in 0..length {
                    a[i] *= b[i];
                    if i % 256 == 255 {
                        super::work::checkpoint().await;
                    }
                }
                self.legacy_transform_work(&mut a, true).await;
                for i in 0..n {
                    values[i] = a[i] * chirp[i] / length as f64;
                    if i % 256 == 255 {
                        super::work::checkpoint().await;
                    }
                }
            }
            super::work::checkpoint().await;
        })
    }

    /// Live transforms recurse at most once, through Bluestein's power-of-two
    /// convolution, which `direct_work` serves, so no future is boxed.
    pub async fn transform_work(&mut self, values: &mut [Complex64], inverse: bool) {
        let n = values.len();
        if !super::work::is_live() {
            if !super::work::is_plain() {
                self.legacy_transform_work(values, inverse).await;
                return;
            }
            self.transform(values, inverse);
            super::work::checkpoint().await;
            return;
        }
        if n <= 256 || Self::factors(n).is_some() {
            self.direct_work(values, inverse).await;
            return;
        }
        let m = (2 * n - 1).next_power_of_two();
        let chirp = Self::table_work(n, true).await;
        let mut a = lease(m);
        let mut b = lease(m);
        for start in (0..m).step_by(1024) {
            for i in start..(start + 1024).min(m) {
                let c = |j: usize| if inverse { chirp[j].conj() } else { chirp[j] };
                a.push(if i < n {
                    values[i] * c(i)
                } else {
                    Complex64::default()
                });
                b.push(if i < n {
                    c(i).conj()
                } else if m - i < n {
                    c(m - i).conj()
                } else {
                    Complex64::default()
                });
            }
            super::work::checkpoint().await;
        }
        self.direct_work(&mut a, false).await;
        self.direct_work(&mut b, false).await;
        for (aa, bb) in a.chunks_mut(1024).zip(b.chunks(1024)) {
            for (x, y) in aa.iter_mut().zip(bb) {
                *x *= y;
            }
            super::work::checkpoint().await;
        }
        self.direct_work(&mut a, true).await;
        for start in (0..n).step_by(1024) {
            for i in start..(start + 1024).min(n) {
                values[i] = a[i] * if inverse { chirp[i].conj() } else { chirp[i] } / m as f64;
            }
            super::work::checkpoint().await;
        }
    }

    fn factors(n: usize) -> Option<usize> {
        (2..=(n as f64).sqrt() as usize)
            .rev()
            .find(|&a| n % a == 0 && n / a <= 2048)
    }

    /// A live transform of at most 256 points or with a factor pair of
    /// sub-plans; a power of two up to 2^22 always has one.
    async fn direct_work(&mut self, values: &mut [Complex64], inverse: bool) {
        let n = values.len();
        if n <= 256 {
            Self::subplan_work(n, inverse).await;
            self.transform(values, inverse);
            super::work::checkpoint().await;
            return;
        }
        let n1 = Self::factors(n).expect("a factored transform");
        let n2 = n / n1;
        let twiddles = Self::table_work(n, false).await;
        let mut intermediate = lease(n);
        for chunk in values.chunks(1024) {
            intermediate.extend_from_slice(chunk);
            super::work::checkpoint().await;
        }
        let (column_fft, mut column_scratch) = Self::subplan_work(n2, inverse).await;
        super::work::checkpoint().await;
        let (row_fft, mut row_scratch) = Self::subplan_work(n1, inverse).await;
        super::work::checkpoint().await;
        let mut column = lease(n2);
        column.resize(n2, Complex64::default());
        for j1 in 0..n1 {
            for j2 in 0..n2 {
                column[j2] = values[j2 * n1 + j1];
            }
            column_fft.process_with_scratch(&mut column, &mut column_scratch);
            for k2 in 0..n2 {
                let w = twiddles[j1 * k2 % n];
                intermediate[j1 * n2 + k2] = column[k2] * if inverse { w.conj() } else { w };
            }
            super::work::checkpoint().await;
        }
        let mut row = lease(n1);
        row.resize(n1, Complex64::default());
        for k2 in 0..n2 {
            for j1 in 0..n1 {
                row[j1] = intermediate[j1 * n2 + k2];
            }
            row_fft.process_with_scratch(&mut row, &mut row_scratch);
            for k1 in 0..n1 {
                values[k2 + n2 * k1] = row[k1];
            }
            super::work::checkpoint().await;
        }
    }

    async fn table_work(n: usize, chirp: bool) -> Arc<Vec<Complex64>> {
        if let Some(table) = PLANS.with_borrow_mut(|store| store.table(n, chirp)) {
            return table;
        }
        let mut table = Vec::with_capacity(n);
        for start in (0..n).step_by(1024) {
            for i in start..(start + 1024).min(n) {
                let phase = if chirp {
                    (i as u64 * i as u64 % (2 * n) as u64) as f64 / 2.0
                } else {
                    i as f64
                };
                let (im, re) = super::sincos::sin_cos(-std::f64::consts::TAU * phase / n as f64);
                table.push(Complex64::new(re, im));
            }
            super::work::checkpoint().await;
        }
        let table = Arc::new(table);
        PLANS.with_borrow_mut(|store| store.retain_table(n, chirp, Arc::clone(&table)));
        table
    }

    /// Drops this thread's plans and tables, so the next transforms build
    /// them as a cold start does.
    // For the unit inventory's cold passes only.
    #[doc(hidden)]
    pub fn forget(&mut self) {
        PLANS.with_borrow_mut(|store| *store = PlanStore::default());
    }

    pub fn live_limits(&self) {
        PLANS.with_borrow_mut(|store| {
            store.limits = (MAX_CACHED_SIZES, LIVE_CACHED_POINTS, LIVE_SCRATCH_POINTS);
            while store.points > store.limits.1 || store.scratch_points > store.limits.2 {
                store.evict();
            }
        });
    }

    // Only bounded scalar sub-plans reach the opaque RustFFT planner. Separate
    // forward/inverse construction, scratch initialization and execution units;
    // never plan or zero an original-size live transform in one poll.
    async fn subplan_work(n: usize, inverse: bool) -> (Arc<dyn Fft<f64>>, Lease<Complex64>) {
        assert!(n <= 2048);
        let cached = PLANS.with_borrow(|store| {
            store.plans.iter().find(|p| p.n == n).map(|plan| {
                (
                    Arc::clone(if inverse {
                        &plan.inverse
                    } else {
                        &plan.forward
                    }),
                    plan.scratch.len(),
                )
            })
        });
        let (fft, scratch) = if let Some(cached) = cached {
            cached
        } else {
            let mut planner = FftPlannerScalar::new();
            let forward = planner.plan_fft_forward(n);
            super::work::checkpoint().await;
            let backward = planner.plan_fft_inverse(n);
            super::work::checkpoint().await;
            let scratch = super::work::collect(std::iter::repeat_n(
                Complex64::default(),
                forward
                    .get_inplace_scratch_len()
                    .max(backward.get_inplace_scratch_len()),
            ))
            .await
            .into_vec();
            let retained = (
                Arc::clone(if inverse { &backward } else { &forward }),
                scratch.len(),
            );
            PLANS.with_borrow_mut(|store| {
                while store.plans.len() + store.tables.len() >= store.limits.0
                    || store.points + n > store.limits.1
                    || store.scratch_points + scratch.len() > store.limits.2
                    || store.plans.iter().map(|p| p.n).sum::<usize>() + n > LIVE_PLAN_POINTS
                {
                    store.evict();
                }
                store.points += n;
                store.scratch_points += scratch.len();
                store.planned_sizes += 1;
                store.plans.push(Plan {
                    n,
                    forward,
                    inverse: backward,
                    scratch,
                });
            });
            super::work::checkpoint().await;
            retained
        };
        let scratch =
            super::work::collect(std::iter::repeat_n(Complex64::default(), scratch)).await;
        (fft, scratch)
    }

    pub fn storage_stats(&self) -> (usize, usize, usize) {
        PLANS.with_borrow(|store| {
            (
                store.points,
                store.scratch_points * size_of::<Complex64>(),
                store
                    .tables
                    .iter()
                    .map(|t| t.values.len() * size_of::<Complex64>())
                    .sum(),
            )
        })
    }

    pub fn planned_sizes(&self) -> usize {
        PLANS.with_borrow(|store| store.planned_sizes)
    }

    pub fn cache_hits(&self) -> usize {
        PLANS.with_borrow(|store| store.hits)
    }

    pub fn cached_points(&self) -> usize {
        PLANS.with_borrow(|store| store.points)
    }

    pub fn scratch_bytes(&self) -> Vec<(usize, usize)> {
        PLANS.with_borrow(|store| {
            store
                .plans
                .iter()
                .map(|p| (p.n, p.scratch.len() * size_of::<Complex64>()))
                .collect()
        })
    }

    pub fn twiddle_bytes(&self) -> usize {
        PLANS.with_borrow(|store| {
            store
                .tables
                .iter()
                .map(|t| t.values.len() * size_of::<Complex64>())
                .sum()
        })
    }

    pub fn spectrum(&mut self, x: &[f64], n: usize) -> Result<Spectrum, &'static str> {
        self.spectrum_bounded(x, n, MAX_SAMPLES)
    }

    pub async fn spectrum_work(&mut self, x: &[f64], n: usize) -> Result<Spectrum, &'static str> {
        self.spectrum_bounded_work(x, n, MAX_SAMPLES).await
    }

    pub fn spectrum_bounded(
        &mut self,
        x: &[f64],
        n: usize,
        limit: usize,
    ) -> Result<Spectrum, &'static str> {
        if n == 0 || n > limit {
            return Err("FFT length must be in 1..=768000");
        }
        let window = hann(x.len());
        let mut bins = vec![Complex64::default(); n];
        for ((z, &sample), &w) in bins.iter_mut().zip(x).zip(&window) {
            z.re = sample * w;
        }
        self.transform(&mut bins, false);
        bins.truncate(n / 2 + 1);
        let magnitude: Vec<_> = bins.iter().map(|z| z.re.hypot(z.im)).collect();
        let power = magnitude.iter().map(|v| v * v).collect::<Vec<_>>();
        let step = 1.0 / (n as f64 * (1.0 / 48000.0));
        let frequency = (0..bins.len()).map(|i| i as f64 * step).collect::<Vec<_>>();
        Ok(Spectrum {
            bins: bins.into(),
            magnitude: magnitude.into(),
            power: power.into(),
            frequency: frequency.into(),
        })
    }

    pub async fn spectrum_bounded_work(
        &mut self,
        x: &[f64],
        n: usize,
        limit: usize,
    ) -> Result<Spectrum, &'static str> {
        if n == 0 || n > limit {
            return Err("FFT length must be in 1..=768000");
        }
        let mut window = lease(x.len());
        for i in 0..x.len() {
            let position = (1.0 - x.len() as f64) + 2.0 * i as f64;
            window.push(if x.len() == 1 {
                1.0
            } else {
                0.5 + 0.5 * (std::f64::consts::PI * position / (x.len() as f64 - 1.0)).cos()
            });
            if i % 256 == 255 {
                super::work::checkpoint().await;
            }
        }
        let mut bins = lease(n);
        for i in 0..n {
            bins.push(Complex64::new(
                if i < x.len() { x[i] * window[i] } else { 0.0 },
                0.0,
            ));
            if i % 256 == 255 {
                super::work::checkpoint().await;
            }
        }
        drop(window);
        self.transform_work(&mut bins, false).await;
        bins.truncate(n / 2 + 1);
        let mut magnitude = lease(bins.len());
        let mut power = lease(bins.len());
        let mut frequency = lease(bins.len());
        let step = 1.0 / (n as f64 * (1.0 / 48000.0));
        for (i, z) in bins.iter().enumerate() {
            let value = z.re.hypot(z.im);
            magnitude.push(value);
            power.push(value * value);
            frequency.push(i as f64 * step);
            if i % 256 == 255 {
                super::work::checkpoint().await;
            }
        }
        Ok(Spectrum {
            bins,
            magnitude,
            power,
            frequency,
        })
    }
}

pub struct Spectrum {
    pub bins: Lease<Complex64>,
    pub magnitude: Lease<f64>,
    pub power: Lease<f64>,
    pub frequency: Lease<f64>,
}

pub fn hann(n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| {
            let position = (1.0 - n as f64) + 2.0 * i as f64;
            0.5 + 0.5 * (std::f64::consts::PI * position / (n as f64 - 1.0)).cos()
        })
        .collect()
}

pub type PeakPair = (usize, usize, f64, f64, f64);

pub fn peak_pair(mag: &[f64], freq: &[f64]) -> Option<PeakPair> {
    let band: Vec<_> = (0..mag.len())
        .filter(|&i| freq[i] > 300.0 && freq[i] < 2900.0)
        .collect();
    if band.len() < 5 {
        return None;
    }
    let mut sorted: Vec<_> = band.iter().map(|&i| mag[i]).collect();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    let median = if sorted.len() % 2 == 0 {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    };
    let floor = median + 1e-12;
    let mut peaks: Vec<_> = (2..band.len() - 2)
        .filter(|&i| {
            let value = mag[band[i]];
            value
                == band[i - 2..i + 3]
                    .iter()
                    .map(|&j| mag[j])
                    .fold(f64::NEG_INFINITY, f64::max)
                && value > 4.0 * floor
        })
        .collect();
    // Stable sorting preserves ascending bin index for equal magnitudes.
    peaks.sort_by(|&i, &j| mag[band[j]].partial_cmp(&mag[band[i]]).unwrap());
    let a = *peaks.first()?;
    let c = *peaks
        .iter()
        .skip(1)
        .find(|&&i| (freq[band[i]] - freq[band[a]]).abs() > 60.0)?;
    let (a, c) = if freq[band[a]] <= freq[band[c]] {
        (band[a], band[c])
    } else {
        (band[c], band[a])
    };
    Some((
        a,
        c,
        freq[a],
        freq[c],
        mag[a].min(mag[c]) / mag[a].max(mag[c]),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zeros(n: usize) -> Vec<Complex64> {
        vec![Complex64::default(); n]
    }

    #[test]
    fn subplan_survives_eviction_between_polls() {
        std::thread::spawn(|| {
            PLANS.with_borrow_mut(|store| *store = PlanStore::default());
            let mut future = Box::pin(FftCache::subplan_work(113, false));
            let mut ctx = std::task::Context::from_waker(std::task::Waker::noop());
            let mut evicted = false;
            loop {
                match future.as_mut().poll(&mut ctx) {
                    std::task::Poll::Ready((fft, _)) => {
                        assert_eq!(fft.len(), 113);
                        assert!(evicted);
                        break;
                    }
                    std::task::Poll::Pending => {
                        PLANS.with_borrow_mut(|store| {
                            if store.plans.iter().any(|p| p.n == 113) {
                                while !store.plans.is_empty() || !store.tables.is_empty() {
                                    store.evict();
                                }
                                evicted = true;
                            }
                        });
                    }
                }
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn live_cold_warm_planning_keeps_every_output_bit() {
        std::thread::spawn(|| {
            let _scope = super::super::work::LiveScope::enter();
            for n in [113, 256, 257, 5771, 14400, 65537, 96000] {
                PLANS.with_borrow_mut(|store| *store = PlanStore::default());
                let input: Vec<_> = (0..n)
                    .map(|i| Complex64::new((i as f64 * 0.31).sin(), 0.0))
                    .collect();
                let mut cold = input.clone();
                super::super::work::complete(FftCache.transform_work(&mut cold, false));
                for _ in 0..3 {
                    let mut warm = input.clone();
                    super::super::work::complete(FftCache.transform_work(&mut warm, false));
                    assert!(
                        cold.iter()
                            .zip(&warm)
                            .all(|(a, b)| a.re.to_bits() == b.re.to_bits()
                                && a.im.to_bits() == b.im.to_bits()),
                        "n={n}"
                    );
                }
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn resumable_decomposition_matches_single_plan() {
        let _scope = super::super::work::LiveScope::enter();
        for n in [5771, 14400, 96000] {
            let input: Vec<_> = (0..n)
                .map(|i| Complex64::new((i as f64 * 0.31).sin(), 0.0))
                .collect();
            let mut expected = input.clone();
            FftCache.transform(&mut expected, false);
            let mut actual = input;
            super::super::work::complete(FftCache.transform_work(&mut actual, false));
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (*a - *b).norm() < 1e-8),
                "n={n}"
            );
        }
    }

    #[test]
    fn resumable_decomposition_has_bitwise_resume() {
        let _scope = super::super::work::LiveScope::enter();
        for n in [
            32, 113, 257, 5771, 65537, 13584, 14400, 16000, 16384, 19200, 60000, 92760, 95520,
            96000, 384000,
        ] {
            let mut seed = 22103u32;
            let input: Vec<_> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    Complex64::new((seed >> 8) as f64 / 8388608.0 - 1.0, 0.0)
                })
                .collect();
            for inverse in [false, true] {
                let mut original = input.clone();
                FftCache.transform(&mut original, inverse);
                let mut uninterrupted = input.clone();
                super::super::work::complete(FftCache.transform_work(&mut uninterrupted, inverse));
                let maximum = original
                    .iter()
                    .zip(&uninterrupted)
                    .map(|(a, b)| (*a - *b).norm())
                    .fold(0.0, f64::max);
                assert!(maximum < 1e-8, "n={n}, inverse={inverse}: {maximum}");
                let mut resumed = input.clone();
                {
                    let mut cache = FftCache;
                    let mut future = std::pin::pin!(cache.transform_work(&mut resumed, inverse));
                    let mut ctx = std::task::Context::from_waker(std::task::Waker::noop());
                    let mut count = 0;
                    loop {
                        match future.as_mut().poll(&mut ctx) {
                            std::task::Poll::Ready(()) => break,
                            std::task::Poll::Pending => {
                                count += 1;
                                if count == 3 {
                                    super::super::work::complete(
                                        FftCache.transform_work(&mut zeros(256), false),
                                    );
                                }
                            }
                        }
                    }
                    assert!(count > 0);
                }
                assert!(resumed.iter().zip(&uninterrupted).all(|(a, b)| (
                    a.re.to_bits(),
                    a.im.to_bits()
                ) == (
                    b.re.to_bits(),
                    b.im.to_bits()
                )));
            }
        }
    }

    #[test]
    fn plain_work_retains_single_plan_arithmetic() {
        let _scope = super::super::work::LiveScope::select(false);
        let mut expected: Vec<_> = (0..5771)
            .map(|i| Complex64::new((i as f64).sin(), 0.0))
            .collect();
        let mut actual = expected.clone();
        FftCache.transform(&mut expected, false);
        super::super::work::complete(FftCache.transform_work(&mut actual, false));
        assert_eq!(actual, expected);
    }

    #[test]
    fn decomposed_tables_share_the_bounded_store_accounting() {
        let _scope = super::super::work::LiveScope::enter();
        FftCache.live_limits();
        for n in [5771, 65537, 96000, 95520, 92760, 60000] {
            super::super::work::complete(FftCache.transform_work(&mut zeros(n), false));
            PLANS.with_borrow(|store| {
                assert!(store.points <= LIVE_CACHED_POINTS);
                assert!(store.scratch_points <= LIVE_SCRATCH_POINTS);
                assert_eq!(
                    store.points,
                    store.plans.iter().map(|p| p.n).sum::<usize>()
                        + store.tables.iter().map(|t| t.values.len()).sum::<usize>()
                );
                assert!(store.tables.len() + store.plans.len() <= MAX_CACHED_SIZES);
            });
        }
        assert!(FftCache.twiddle_bytes() > 0);
    }

    #[test]
    fn thread_local_reuse_and_isolation() {
        std::thread::spawn(|| {
            let mut first = FftCache;
            first.transform(&mut zeros(32), false);
            let mut second = FftCache;
            second.transform(&mut zeros(32), true);
            assert_eq!(second.planned_sizes(), 1);
            assert_eq!(second.cache_hits(), 1);
            std::thread::spawn(|| {
                assert_eq!(FftCache.planned_sizes(), 0);
                assert_eq!(FftCache.cache_hits(), 0);
            })
            .join()
            .unwrap();
            assert_eq!(first.planned_sizes(), 1);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn recency_and_size_limit() {
        let mut store = PlanStore {
            limits: (3, 1000, 1000),
            ..PlanStore::default()
        };
        for n in [32, 33, 34, 32, 35] {
            store.transform(&mut zeros(n), false);
        }
        assert_eq!(
            store.plans.iter().map(|p| p.n).collect::<Vec<_>>(),
            [34, 32, 35]
        );
        assert_eq!((store.planned_sizes, store.hits), (4, 1));
        store.transform(&mut zeros(33), true);
        assert_eq!((store.planned_sizes, store.hits), (5, 1));
    }

    #[test]
    fn retained_lengths_and_scratch_are_bounded() {
        let mut store = PlanStore {
            limits: (64, 100, 100),
            ..PlanStore::default()
        };
        for n in [32, 64, 48, 101, 64] {
            store.transform(&mut zeros(n), false);
            assert!(store.points <= 100);
            assert!(store.scratch_points <= 100);
            assert_eq!(store.points, store.plans.iter().map(|p| p.n).sum::<usize>());
            assert_eq!(
                store.scratch_points,
                store.plans.iter().map(|p| p.scratch.len()).sum::<usize>()
            );
        }
        let mut store = PlanStore {
            limits: (64, 1000, 0),
            ..PlanStore::default()
        };
        store.transform(&mut zeros(101), false);
        assert!(store.plans.is_empty());
    }

    #[test]
    fn cached_arithmetic_matches_fresh_plans_bitwise() {
        let mut store = PlanStore::default();
        for n in [32, 113, 13584, 14400, 16000, 16384, 19200, 384000] {
            let input: Vec<_> = (0..n)
                .map(|i| Complex64::new((i as f64 * 0.31).sin(), (i as f64 * 0.17).cos()))
                .collect();
            for inverse in [false, true, false, true] {
                let mut expected = input.clone();
                let mut planner = FftPlannerScalar::new();
                let fft = if inverse {
                    planner.plan_fft_inverse(n)
                } else {
                    planner.plan_fft_forward(n)
                };
                let mut scratch = zeros(fft.get_inplace_scratch_len());
                fft.process_with_scratch(&mut expected, &mut scratch);
                let mut actual = input.clone();
                store.transform(&mut actual, inverse);
                for (a, b) in actual.iter().zip(&expected) {
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits())
                    );
                }
            }
        }
        assert_eq!((store.planned_sizes, store.hits), (8, 24));
    }
}
