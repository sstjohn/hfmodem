// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use super::p1_tones::{Arithmetic, MarkSpace, Readout, StreamPair};
use super::spectral::FftCache;
use super::work::{Lease, lease};
use rustfft::num_complex::Complex64;

pub fn median(xs: &mut [f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.sort_unstable_by(f64::total_cmp);
    let n = xs.len();
    if n % 2 == 0 {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    } else {
        xs[n / 2]
    }
}

async fn median_work(mut xs: Lease<f64>) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    super::work::sort(&mut xs, f64::total_cmp).await;
    let n = xs.len();
    if n % 2 == 0 {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    } else {
        xs[n / 2]
    }
}

pub struct Spectrum {
    pub mag: Lease<f64>,
    pub n: usize,
}
impl Spectrum {
    pub fn new(audio: &[f32], window: bool) -> Self {
        if audio.is_empty() {
            return Self {
                mag: Lease::default(),
                n: 0,
            };
        }
        let n = audio.len();
        let mut z: Vec<_> = audio
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let w = if !window || n == 1 {
                    1.0
                } else {
                    0.5 + 0.5
                        * (std::f64::consts::PI * (1.0 - n as f64 + 2.0 * i as f64)
                            / (n - 1) as f64)
                            .cos()
                };
                Complex64::new(x as f64 * w, 0.0)
            })
            .collect();
        FftCache.transform(&mut z, false);
        Self {
            mag: z[..n / 2 + 1]
                .iter()
                .map(|x| x.norm())
                .collect::<Vec<_>>()
                .into(),
            n,
        }
    }

    pub async fn new_work(audio: &[f32], window: bool) -> Self {
        if audio.is_empty() {
            return Self {
                mag: Lease::default(),
                n: 0,
            };
        }
        let n = audio.len();
        let mut z = lease(n);
        for (i, &x) in audio.iter().enumerate() {
            if i % 256 == 0 {
                super::work::checkpoint().await;
            }
            let w = if !window || n == 1 {
                1.0
            } else {
                0.5 + 0.5
                    * (std::f64::consts::PI * (1.0 - n as f64 + 2.0 * i as f64) / (n - 1) as f64)
                        .cos()
            };
            z.push(Complex64::new(x as f64 * w, 0.0));
        }
        super::work::checkpoint().await;
        FftCache.transform_work(&mut z, false).await;
        super::work::checkpoint().await;
        let mut mag = lease(n / 2 + 1);
        for chunk in z[..n / 2 + 1].chunks(256) {
            mag.extend(chunk.iter().map(|x| x.norm()));
            super::work::checkpoint().await;
        }
        Self { mag, n }
    }
    fn frequency(&self, i: usize) -> f64 {
        i as f64 * (1.0 / (self.n as f64 * (1.0 / 48000.0)))
    }
    async fn values_work(&self, keep: impl Fn(f64) -> bool) -> Lease<f64> {
        let mut count = 0;
        for i in 0..self.mag.len() {
            count += usize::from(keep(self.frequency(i)));
            if i % 128 == 127 {
                super::work::checkpoint().await;
            }
        }
        let mut out = lease(count);
        for (i, &x) in self.mag.iter().enumerate() {
            if keep(self.frequency(i)) {
                out.push(x);
            }
            if i % 128 == 127 {
                super::work::checkpoint().await;
            }
        }
        out
    }
    fn mean(&self, keep: impl Fn(f64) -> bool) -> f64 {
        let xs = (self.mag.iter().enumerate())
            .filter_map(|(i, &x)| keep(self.frequency(i)).then_some(x));
        let n = xs.clone().count();
        xs.sum::<f64>() / n as f64
    }
    pub fn fsk(&self) -> (bool, [f64; 2]) {
        super::work::complete(self.fsk_work())
    }
    pub async fn fsk_work(&self) -> (bool, [f64; 2]) {
        if self.n < 1920 {
            return (false, [0.0; 2]);
        }
        let floor = median_work(
            self.values_work(|f| f > 300.0 && f < 2700.0 && !(f > 1300.0 && f < 1700.0))
                .await,
        )
        .await
            + 1e-9;
        let mark = self
            .values_work(|f| f > 1340.0 && f < 1460.0)
            .await
            .iter()
            .copied()
            .fold(0.0, f64::max);
        let space = self
            .values_work(|f| f > 1540.0 && f < 1660.0)
            .await
            .iter()
            .copied()
            .fold(0.0, f64::max);
        let peak = self
            .values_work(|f| f > 300.0 && f < 2700.0)
            .await
            .iter()
            .copied()
            .fold(0.0, f64::max);
        let (mut first, mut last, mut count) = (0.0, 0.0, 0);
        for (i, &x) in self.mag.iter().enumerate() {
            let f = self.frequency(i);
            if f > 300.0 && f < 2700.0 && x > 0.2 * peak {
                if count == 0 {
                    first = f;
                }
                last = f;
                count += 1;
            }
            if i % 128 == 127 {
                super::work::checkpoint().await;
            }
        }
        let bw = if count < 2 { 0.0 } else { last - first };
        let margins = [mark.min(space) - 6.0 * floor, 450.0 - bw];
        (margins[0] > 0.0 && margins[1] >= 0.0, margins)
    }
    pub fn centres(&self) -> (Lease<f64>, Lease<f64>) {
        let df = 48000.0 / self.n as f64;
        let tone = |hz: f64| {
            let a = ((hz - 25.0) / df) as usize;
            let b = (((hz + 25.0) / df) as usize + 1).min(self.mag.len());
            self.mag[a.min(b)..b].iter().map(|x| x * x).sum::<f64>()
        };
        let lo: [f64; 43] = std::array::from_fn(|i| tone(350.0 + i as f64 * 50.0));
        let hi: [f64; 43] = std::array::from_fn(|i| tone(550.0 + i as f64 * 50.0));
        let mut both = [0.0; 86];
        both[..43].copy_from_slice(&lo);
        both[43..].copy_from_slice(&hi);
        let floor = median(&mut both) + 1e-30;
        let margins = super::work::leased(lo.iter().zip(&hi).map(|(a, b)| a.min(*b) - 1.5 * floor));
        let mut centres = lease(43);
        centres.extend(
            (0..43)
                .filter(|&i| margins[i] > 0.0)
                .map(|i| 450.0 + i as f64 * 50.0),
        );
        (centres, margins)
    }
}

pub fn half_height(xs: &[f64], lo: usize, hi: usize) -> (usize, usize) {
    super::work::complete(half_height_work(xs, lo, hi))
}
async fn half_height_work(xs: &[f64], lo: usize, hi: usize) -> (usize, usize) {
    let floor = if lo == 0 && hi == xs.len() {
        0.0
    } else {
        median_work(super::work::leased(
            xs[lo.saturating_sub(50)..lo]
                .iter()
                .chain(&xs[hi..(hi + 50).min(xs.len())])
                .copied(),
        ))
        .await
    };
    let half =
        0.5 * (floor + median_work(super::work::collect(xs[lo..hi].iter().copied()).await).await);
    let (mut a, mut b) = (lo, hi - 1);
    while a > 0 && xs[a - 1] >= half {
        a -= 1;
        if (a + b) % 128 == 0 {
            super::work::checkpoint().await;
        }
    }
    while a < b && xs[a] < half {
        a += 1;
        if (a + b) % 128 == 0 {
            super::work::checkpoint().await;
        }
    }
    while b + 1 < xs.len() && xs[b + 1] >= half {
        b += 1;
        if (a + b) % 128 == 0 {
            super::work::checkpoint().await;
        }
    }
    while b > a && xs[b] < half {
        b -= 1;
        if (a + b) % 128 == 0 {
            super::work::checkpoint().await;
        }
    }
    (a, b)
}

pub fn runs(p1: &[f64], wide: &[f64], ts: &[f64]) -> Vec<(f64, f64)> {
    super::work::complete(runs_work(p1, wide, ts)).into_vec()
}
pub async fn runs_work(p1: &[f64], wide: &[f64], ts: &[f64]) -> Lease<(f64, f64)> {
    let xs = super::work::collect(
        p1.iter()
            .zip(wide)
            .map(|(&p, &w)| if w < 2.5 { p } else { 0.0 }),
    )
    .await;
    let mut on = super::work::collect(xs.iter().map(|&x| x > 4.0)).await;
    let mut gap = 0;
    for i in 0..on.len() {
        if i % 128 == 127 {
            super::work::checkpoint().await;
        }
        if !on[i] {
            gap += 1;
        } else {
            if gap > 0 && gap <= 20 {
                on[i - gap..i].fill(true);
            }
            gap = 0;
        }
    }
    let (mut out, mut i) = (Lease::default(), 0);
    while i < on.len() {
        if i % 128 == 0 {
            super::work::checkpoint().await;
        }
        if !on[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < on.len() && on[j] {
            j += 1;
            if j % 128 == 0 {
                super::work::checkpoint().await;
            }
        }
        let (a, b) = half_height_work(&xs, i, j).await;
        super::work::push(&mut out, (ts[a], (b - a) as f64 * 0.001)).await;
        i = j;
    }
    out
}

pub fn cs_length(runs: &[(f64, f64)]) -> Lease<(f64, f64)> {
    let mut out = lease(runs.len());
    out.extend(
        runs.iter()
            .copied()
            .filter(|&(_, d)| (0.06..=0.26).contains(&d)),
    );
    out
}

pub fn reply_tones(audio: &[f32], arithmetic: Arithmetic) -> Result<Vec<[f64; 2]>, &'static str> {
    super::work::complete(reply_tones_work(audio, &mut MarkSpace::request(arithmetic)))
        .map(Lease::into_vec)
}

pub async fn reply_tones_work(
    audio: &[f32],
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> Result<Lease<[f64; 2]>, &'static str> {
    if audio.len() < 1920 {
        return Ok(Lease::default());
    }
    let mut bank = marks.bank_work(0, audio, 0, 0..audio.len()).await?;
    let mut out = lease((audio.len() - 480).div_ceil(240));
    for i in (0..audio.len() - 480).step_by(240) {
        let tones = bank
            .read_work(i as i64, 480, 480, false, Readout::Magnitudes)
            .await?;
        out.push(tones.magnitudes[0].map(|x| x as f64));
    }
    Ok(out)
}

pub fn reply(audio: &[f32], arithmetic: Arithmetic) -> Result<Option<[f64; 3]>, &'static str> {
    super::work::complete(reply_work(audio, &mut MarkSpace::request(arithmetic)))
}

pub async fn reply_work(
    audio: &[f32],
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> Result<Option<[f64; 3]>, &'static str> {
    let tones = reply_tones_work(audio, marks).await?;
    let m = super::work::leased(tones.iter().map(|x| x[0]));
    let s = super::work::leased(tones.iter().map(|x| x[1]));
    let mm = m.iter().copied().fold(0.0, f64::max);
    let sm = s.iter().copied().fold(0.0, f64::max);
    if mm <= 0.0 || sm <= 0.0 {
        return Ok(None);
    }
    let tot = super::work::leased(m.iter().zip(&*s).map(|(a, b)| a + b));
    // NumPy valid convolution swaps its operands when the kernel is longer.
    let span = 24;
    let sums = if tot.len() >= span {
        super::work::leased(tot.windows(span).map(|w| w.iter().sum::<f64>()))
    } else {
        super::work::leased(std::iter::repeat_n(tot.iter().sum(), span - tot.len() + 1))
    };
    let mut k = 0;
    for i in 1..sums.len() {
        if sums[i] > sums[k] {
            k = i;
        }
    }
    let mut burst = &audio[(k * 240).min(audio.len())..(k * 240 + 19200).min(audio.len())];
    if burst.len() < 960 {
        burst = audio;
    }
    let sp = Spectrum::new_work(burst, true).await;
    let guard = sp.mean(|f| (f > 900.0 && f < 1200.0) || (f > 1800.0 && f < 2100.0)) + 1e-12;
    let mark = sp.mean(|f| f > 1360.0 && f < 1440.0) / guard;
    let space = sp.mean(|f| f > 1560.0 && f < 1640.0) / guard;
    if 0.5 * (mark + space) < 2.0 || mark.min(space) < 1.7 {
        return Ok(None);
    }
    let peak = tot.iter().copied().fold(0.0, f64::max);
    let hot = tot.iter().filter(|&&x| x > 0.4 * peak).count();
    let ms = hot as f64 * 240.0 / 48000.0 * 1000.0;
    if ms < 120.0 || hot as f64 / tot.len() as f64 > 0.55 {
        return Ok(None);
    }
    let (mut active, mut both) = (0, 0);
    for (&a, &b) in m.iter().zip(&*s) {
        let (a, b) = (a > 0.35 * mm, b > 0.35 * sm);
        active += usize::from(a || b);
        both += usize::from(a && b);
    }
    let conc = if active == 0 {
        0.0
    } else {
        both as f64 / active as f64
    };
    Ok((0.05..=0.55)
        .contains(&conc)
        .then_some([ms, conc, 20.0 * mark.min(space).log10()]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiny_runs_and_wide_veto() {
        let ts = [0.0, 0.001, 0.002, 0.003, 0.004];
        assert_eq!(
            runs(&[0.0, 6.0, 6.0, 0.0, 0.0], &[0.0; 5], &ts),
            vec![(0.001, 0.001)]
        );
        assert!(runs(&[6.0; 5], &[2.5; 5], &ts).is_empty());
        assert!(runs(&[], &[], &[]).is_empty());
    }
}
