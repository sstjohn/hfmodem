// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use super::p1_tones::{Arithmetic, MAX_SAMPLES, MarkSpace, Readout, StreamPair};
use super::p1_words::{self, BITS};
use super::work::{Lease, lease, leased};
use arrayvec::ArrayVec;

const SPS: usize = 480;
const FS: f64 = 48000.0;
pub const STAGES: [&str; 3] = [
    "RX_STAGE:p1.sync_timing:v1",
    "RX_STAGE:p1.demod_softs:v1",
    "RX_STAGE:p1.decision:v1",
];
pub const SORT: &str = "numpy-aquicksort-f64-small15-v1";
pub type Cs = (usize, u32, u8);

pub struct Attempt {
    pub start: usize,
    pub parent: usize,
    pub role: &'static str,
    pub differences: [f64; BITS],
    pub bit_margins: [f64; BITS],
    pub bits: [u8; BITS],
    pub split: Option<f64>,
    pub eye: Option<f64>,
    pub alias: Option<f64>,
    pub cs: Option<Cs>,
    pub reason: &'static str,
}

pub struct Pass {
    pub kind: &'static str,
    pub bounds: (usize, usize),
    pub padding: usize,
    pub eligibility: Lease<f64>,
    pub starts: Lease<usize>,
    pub scores: Lease<f64>,
    pub ranked: Lease<usize>,
    pub origin: Option<usize>,
    pub attempts: Lease<Attempt>,
    pub selected: Option<usize>,
}

pub struct Control {
    pub passes: Lease<Pass>,
    pub cs: Option<Cs>,
    pub source: Option<&'static str>,
}

fn sum12(x: &[f64; BITS]) -> f64 {
    let mut sum = ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
    for v in &x[8..] {
        sum += v;
    }
    0.0 + sum
}

fn median(mut x: [f64; BITS]) -> f64 {
    x.sort_unstable_by(f64::total_cmp);
    (x[5] + x[6]) / 2.0
}

pub fn decide(mark: &[f64; BITS], space: &[f64; BITS]) -> ([u8; BITS], f64) {
    let d = std::array::from_fn(|j| mark[j] - space[j]);
    let mut order = d;
    order.sort_unstable_by(f64::total_cmp);
    let mid = (order[5] + order[6]) / 2.0;
    (
        d.map(|v| u8::from(v > mid)),
        (order[6] - order[5]) / (sum12(&d.map(f64::abs)) / 12.0).max(1e-12),
    )
}

fn rank(scores: &[f64]) -> Lease<usize> {
    fn sort(v: &[f64], a: &mut [usize]) {
        if a.len() > 16 {
            let r = a.len() - 1;
            let m = r / 2;
            if v[a[m]] > v[a[0]] {
                a.swap(m, 0);
            }
            if v[a[r]] > v[a[m]] {
                a.swap(r, m);
            }
            if v[a[m]] > v[a[0]] {
                a.swap(m, 0);
            }
            let pivot = v[a[m]];
            a.swap(m, r - 1);
            let (mut i, mut j) = (0, r - 1);
            loop {
                i += 1;
                while v[a[i]] > pivot {
                    i += 1;
                }
                j -= 1;
                while pivot > v[a[j]] {
                    j -= 1;
                }
                if i >= j {
                    break;
                }
                a.swap(i, j);
            }
            a.swap(i, r - 1);
            let (lo, hi) = a.split_at_mut(i);
            sort(v, lo);
            sort(v, &mut hi[1..]);
        } else {
            for i in 1..a.len() {
                let value = a[i];
                let mut j = i;
                while j > 0 && v[value] > v[a[j - 1]] {
                    a[j] = a[j - 1];
                    j -= 1;
                }
                a[j] = value;
            }
        }
    }
    let mut order = leased(0..scores.len());
    sort(scores, &mut order);
    order
}

struct Tones {
    values: super::work::Lease<[f32; 2]>,
}
impl Tones {
    /// `x` starts at the kernel's sample `first`.
    async fn new_work(
        x: &[f32],
        first: usize,
        padding: usize,
        marks: &mut MarkSpace<'_, impl StreamPair>,
    ) -> Result<Self, &'static str> {
        let values = marks
            .bank_work(0, x, first as i64, 0..x.len())
            .await?
            .read_work(0, x.len() + padding, SPS, true, Readout::Magnitudes)
            .await?
            .magnitudes;
        if values.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite P1 control tones");
        }
        Ok(Self { values })
    }
    fn env(&self, k: usize) -> f64 {
        self.values[k][0] as f64 + self.values[k][1] as f64
    }
    fn diff(&self, k: usize) -> f64 {
        self.values[k][0] as f64 - self.values[k][1] as f64
    }
    fn eye(&self, start: usize) -> f64 {
        median(std::array::from_fn(|j| {
            self.diff(start + j * SPS).abs() / self.env(start + j * SPS).max(1e-12)
        }))
    }
    fn score(&self, start: usize, head: bool) -> f64 {
        let eye = sum12(&std::array::from_fn(|j| self.diff(start + j * SPS).abs()));
        let at = if head {
            start - 2 * SPS
        } else {
            start + BITS * SPS
        };
        eye - (0.0 + (self.env(at) + self.env(at + SPS)))
    }
    fn read(
        &self,
        start: usize,
        parent: usize,
        role: &'static str,
        head: bool,
        recovery: bool,
    ) -> Attempt {
        let differences = std::array::from_fn(|j| self.diff(start + j * SPS));
        let mut a = Attempt {
            start,
            parent,
            role,
            differences,
            bit_margins: differences,
            bits: [0; BITS],
            split: None,
            eye: None,
            alias: None,
            cs: None,
            reason: "split",
        };
        if head {
            a.eye = Some(self.eye(start));
            a.reason = "eye";
            if a.eye.unwrap() < 0.5 {
                return a;
            }
            let ahead = (self.env(start - 2 * SPS) + self.env(start - SPS)) / 2.0;
            let behind: ArrayVec<f64, 2> = (0..2)
                .map(|j| start + (BITS + j) * SPS)
                .filter(|&k| k < self.values.len())
                .map(|k| self.env(k))
                .collect();
            let behind = if behind.is_empty() {
                0.0
            } else {
                behind.iter().sum::<f64>() / behind.len() as f64
            };
            let word = median(std::array::from_fn(|j| self.env(start + j * SPS)));
            a.alias = Some(behind.max(word) - ahead);
            a.reason = "lead";
            if a.alias.unwrap() <= 0.0 {
                return a;
            }
            a.bits = differences.map(|v| u8::from(v > 0.0));
        } else {
            let mark = std::array::from_fn(|j| self.values[start + j * SPS][0] as f64);
            let space = std::array::from_fn(|j| self.values[start + j * SPS][1] as f64);
            let (bits, split) = decide(&mark, &space);
            a.bits = bits;
            a.split = Some(split);
            let mid = median(differences);
            a.bit_margins = differences.map(|v| v - mid);
            if split < 0.7 {
                return a;
            }
        }
        let got = p1_words::nearest(&a.bits, false);
        a.cs = Some(got);
        a.reason = "errors";
        if got.1 != 0 {
            return a;
        }
        if !head {
            a.reason = "recovery-head";
            if recovery && got.0 == 2 {
                return a;
            }
            a.eye = Some(self.eye(start));
            a.reason = "eye";
            if a.eye.unwrap() < if got.0 >= 4 || recovery { 0.5 } else { 0.35 } {
                return a;
            }
        }
        a.reason = "accepted";
        a
    }
}

fn empty(kind: &'static str, lo: usize, hi: usize, padding: usize) -> Pass {
    Pass {
        kind,
        bounds: (lo, hi),
        padding,
        eligibility: lease(2),
        starts: lease(0),
        scores: lease(0),
        ranked: lease(0),
        origin: None,
        attempts: Lease::default(),
        selected: None,
    }
}

#[cfg(test)]
fn anchored(
    audio: &[f32],
    t0: f64,
    recovery: bool,
    arithmetic: Arithmetic,
) -> Result<Pass, &'static str> {
    super::work::complete(anchored_work(
        audio,
        t0,
        recovery,
        &mut MarkSpace::request(arithmetic),
    ))
}

async fn anchored_work(
    audio: &[f32],
    t0: f64,
    recovery: bool,
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> Result<Pass, &'static str> {
    let half = if recovery { 0.025 } else { 0.015 };
    let want = ((t0 - half) * FS) as i64;
    let lo = (want - 960).max(0) as usize;
    let hi = (((t0 + 0.14 + half) * FS) as usize).min(audio.len());
    let base = (want - lo as i64).max(0) as usize;
    let mut p = empty(if recovery { "recovery" } else { "ordinary" }, lo, hi, 960);
    p.eligibility
        .push(hi as f64 - lo as f64 - (base + BITS * SPS) as f64 + 0.5);
    if hi.saturating_sub(lo) < base + BITS * SPS {
        return Ok(p);
    }
    let t = Tones::new_work(&audio[lo..hi], lo, 960, marks).await?;
    let top = ((2 * (half * FS) as usize) as i64)
        .min(t.values.len() as i64 - base as i64 - 13 * SPS as i64 - 1);
    p.eligibility.push(top as f64 + 0.5);
    if top < 0 {
        return Ok(p);
    }
    let first = if recovery {
        ((half + 0.015) * FS) as usize + 60
    } else {
        0
    };
    p.starts = leased((first..=top as usize).step_by(60).map(|j| base + j));
    p.scores = leased(p.starts.iter().map(|&k| t.score(k, false)));
    p.ranked = rank(&p.scores);
    // Each candidate, then up to six shadows in recovery or one alias otherwise.
    p.attempts = lease(p.ranked.len() * if recovery { 7 } else { 2 });
    for r in 0..p.ranked.len() {
        super::work::checkpoint().await;
        let start = p.starts[p.ranked[r]];
        let selected = p.attempts.len();
        p.attempts
            .push(t.read(start, start, "candidate", false, recovery));
        if p.attempts[selected].reason != "accepted" {
            continue;
        }
        let got = p.attempts[selected].cs.unwrap();
        let mut shadowed = false;
        if recovery {
            'shadows: for bits in [2, 4] {
                for offset in [-60i64, 0, 60] {
                    let earlier = start as i64 - bits * SPS as i64 + offset;
                    if earlier < 0 {
                        continue;
                    }
                    let cast = t.read(earlier as usize, start, "shadow", false, true);
                    shadowed = cast.reason == "accepted" && cast.cs != Some(got);
                    p.attempts.push(cast);
                    if shadowed {
                        break 'shadows;
                    }
                }
            }
        } else if got.0 == 2 && start >= 2 * SPS {
            let margin = t.env(start - 2 * SPS) + t.env(start - SPS)
                - (t.env(start + BITS * SPS) + t.env(start + (BITS + 1) * SPS));
            p.attempts[selected].alias = Some(margin);
            if margin > 0.0 {
                let cast = t.read(start - 2 * SPS, start, "alias", false, false);
                shadowed = cast.reason == "accepted" && cast.cs == Some((3, 0, got.2));
                p.attempts.push(cast);
            }
        }
        if shadowed {
            p.attempts[selected].reason = "shadowed";
            continue;
        }
        p.selected = Some(selected);
        break;
    }
    Ok(p)
}

async fn head_work(
    audio: &[f32],
    t0: f64,
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> Result<Pass, &'static str> {
    let raw_lo = ((t0 - 0.015) * FS) as i64 - 1920;
    let pre = 1920 + raw_lo.min(0);
    let lo = raw_lo.max(0) as usize;
    let hi = ((((t0 + 0.015) * FS) as usize) + 7680).min(audio.len());
    let mut p = empty("head", lo, hi, 0);
    p.eligibility.push(pre as f64 - 960.0 + 0.5);
    if pre < 960 {
        return Ok(p);
    }
    let base = pre as usize;
    let want = base + 1440 + 14 * SPS;
    let captured = hi.saturating_sub(lo);
    // The onset may quantize late. Admit every alignment with twelve real
    // bits, while keeping score-context padding out of the word itself.
    p.eligibility
        .push(captured as f64 - (base + 12 * SPS) as f64 + 0.5);
    if captured < base + 12 * SPS {
        return Ok(p);
    }
    let last = (base + 1440).min(captured - 12 * SPS);
    p.padding = want.saturating_sub(hi - lo);
    let t = Tones::new_work(&audio[lo..hi], lo, p.padding, marks).await?;
    p.starts = leased(base..=last);
    p.scores = lease(p.starts.len());
    for chunk in p.starts.chunks(64) {
        p.scores.extend(chunk.iter().map(|&k| t.score(k, true)));
        super::work::checkpoint().await;
    }
    let mut winner = 0;
    for j in 1..p.scores.len() {
        if p.scores[j] > p.scores[winner] {
            winner = j;
        }
    }
    let origin = p.starts[winner];
    p.origin = Some(origin);
    let trials: ArrayVec<usize, 5> = (-2..=2)
        .map(|j| origin as i64 + j * SPS as i64)
        .filter(|&k| {
            k >= 960
                && k + 12 * (SPS as i64) <= captured as i64
                && k + 13 * (SPS as i64) < t.values.len() as i64
        })
        .map(|k| k as usize)
        .collect();
    let scores: ArrayVec<f64, 5> = trials.iter().map(|&k| t.score(k, true)).collect();
    p.ranked = leased(rank(&scores).iter().map(|&j| trials[j]));
    p.attempts = lease(p.ranked.len());
    for r in 0..p.ranked.len() {
        let start = p.ranked[r];
        let a = t.read(start, start, "candidate", true, false);
        let accepted = a.reason == "accepted";
        p.attempts.push(a);
        if accepted {
            p.selected = Some(p.attempts.len() - 1);
            break;
        }
    }
    Ok(p)
}

pub fn read(
    audio: &[f32],
    t0: f64,
    mode: &str,
    arithmetic: Arithmetic,
) -> Result<Control, &'static str> {
    super::work::complete(read_work(
        audio,
        t0,
        mode,
        &mut MarkSpace::request(arithmetic),
    ))
}

pub async fn read_work(
    audio: &[f32],
    t0: f64,
    mode: &str,
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> Result<Control, &'static str> {
    if audio.len() > MAX_SAMPLES
        || !t0.is_finite()
        || !(0.0..=16.0).contains(&t0)
        || !matches!(
            mode,
            "anchored" | "ordinary" | "recovery" | "head" | "session"
        )
    {
        return Err("invalid P1 control geometry or mode");
    }
    let t0 = if mode == "session" {
        (t0 * FS).round_ties_even() / FS
    } else {
        t0
    };
    let mut c = Control {
        passes: lease(3),
        cs: None,
        source: None,
    };
    let kinds: &[&str] = match mode {
        "ordinary" => &["ordinary"],
        "recovery" => &["recovery"],
        "head" => &["head"],
        "anchored" => &["ordinary", "recovery"],
        _ => &["ordinary", "recovery", "head"],
    };
    for kind in kinds {
        if *kind == "recovery" && c.cs.is_some() {
            continue;
        }
        if *kind == "head" && c.cs.is_some_and(|got| got.0 != 2) {
            continue;
        }
        let p = if *kind == "head" {
            head_work(audio, t0, marks).await?
        } else {
            anchored_work(audio, t0, *kind == "recovery", marks).await?
        };
        c.cs = p.selected.and_then(|j| p.attempts[j].cs);
        c.source = c.cs.map(|_| p.kind);
        c.passes.push(p);
    }
    if mode == "session" && c.source == Some("head") && c.cs.is_some_and(|got| got.0 != 2) {
        c.cs = None;
        c.source = None;
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_tie_and_zero() {
        assert_eq!(decide(&[0.0; 12], &[0.0; 12]), ([0; 12], 0.0));
        assert_eq!(*rank(&[0.0; 5]), vec![0, 1, 2, 3, 4]);
        assert_eq!(
            *rank(&[0.0; 25]),
            vec![
                0, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 23, 12, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
                11, 24
            ]
        );
    }

    #[test]
    fn inclusive_split_and_eye_strict_lead_and_bits() {
        let start = 960;
        let mut t = Tones {
            values: vec![[0.0; 2]; start + 14 * SPS + 1].into(),
        };
        for j in 0..12 {
            t.values[start + j * SPS] = if (p1_words::WORDS[0] >> j) & 1 != 0 {
                [3.0, 1.0]
            } else {
                [1.0, 3.0]
            };
        }
        assert_eq!(t.eye(start), 0.5);
        assert_eq!(
            t.read(start, start, "candidate", true, false).reason,
            "accepted"
        );
        t.values[start - 960] = [4.0, 0.0];
        t.values[start - 480] = [4.0, 0.0];
        assert_eq!(
            t.read(start, start, "candidate", true, false).reason,
            "lead"
        );
        t.values[start - 960][0] = f32::from_bits(4.0f32.to_bits() - 1);
        assert_eq!(
            t.read(start, start, "candidate", true, false).reason,
            "accepted"
        );
        t.values[start + 6 * SPS] = [2.0, 2.0];
        assert_eq!(t.read(start, start, "candidate", true, false).bits[6], 0);
        for word in [0, 5] {
            for j in 0..12 {
                t.values[start + j * SPS] = if (p1_words::WORDS[word] >> j) & 1 != 0 {
                    [27.0, 13.0]
                } else {
                    [13.0, 27.0]
                };
            }
            assert_eq!(t.eye(start), 0.35);
            assert_eq!(
                t.read(start, start, "candidate", false, false).reason,
                if word == 0 { "accepted" } else { "eye" }
            );
            assert_eq!(t.read(start, start, "candidate", false, true).reason, "eye");
        }
        let levels = [3.5, 11.0, 11.0, 11.0, 11.0, 12.5];
        let (mut m, mut s) = (0, 0);
        for j in 0..12 {
            t.values[start + j * SPS] = if (p1_words::WORDS[0] >> j) & 1 != 0 {
                let v = levels[m];
                m += 1;
                [v, 0.0]
            } else {
                let v = levels[s];
                s += 1;
                [0.0, v]
            };
        }
        let a = t.read(start, start, "candidate", false, false);
        assert_eq!(a.split, Some(0.7));
        assert_eq!(a.reason, "accepted");
        let j = (0..12)
            .find(|&j| t.values[start + j * SPS][0] == 3.5)
            .unwrap();
        t.values[start + j * SPS][0] = f32::from_bits(3.5f32.to_bits() - 1);
        assert_eq!(
            t.read(start, start, "candidate", false, false).reason,
            "split"
        );
    }

    #[test]
    fn ordinary_alias_requires_strictly_positive_margin() {
        let mut audio = vec![0.0; 960 + BITS * SPS];
        let mut phase = 0.0f64;
        for j in 0..BITS {
            let frequency = if (p1_words::WORDS[2] >> j) & 1 != 0 {
                1400.0
            } else {
                1600.0
            };
            for sample in &mut audio[960 + j * SPS..960 + (j + 1) * SPS] {
                phase += 2.0 * std::f64::consts::PI * frequency / FS;
                *sample = (0.11 * phase.cos()) as f32;
            }
        }
        let tie = anchored(&audio, 0.035, false, Arithmetic::Scalar).unwrap();
        assert_eq!(*tie.starts, vec![960]);
        assert_eq!(tie.selected, Some(0));
        assert_eq!(tie.attempts[0].cs, Some((2, 0, 0)));
        assert_eq!(tie.attempts[0].alias, Some(0.0));
        assert_eq!(tie.attempts.len(), 1);
        audio[0] = 1e-8;
        let positive = anchored(&audio, 0.035, false, Arithmetic::Scalar).unwrap();
        assert!(positive.attempts[0].alias.unwrap() > 0.0);
        assert_eq!(positive.attempts[1].role, "alias");
        assert_eq!(positive.attempts[0].reason, "shadowed");
        assert_eq!(positive.selected, None);
    }

    #[test]
    fn anchored_bit_requires_strictly_greater_than_median() {
        let differences = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 7.0, 8.0, 9.0, 10.0, 11.0];
        assert_eq!(median(differences), 5.0);
        let (bits, _) = decide(&differences, &[0.0; BITS]);
        assert_eq!(bits, [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]);
    }
}
