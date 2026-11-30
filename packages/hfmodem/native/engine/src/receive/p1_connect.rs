// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use super::coordinates::Frequency;
use super::p1_tones::{Arithmetic, MAX_SAMPLES, MarkSpace, MarkSpaceBank, Readout, StreamPair};
use super::work::{Lease, lease, leased};
use arrayvec::ArrayVec;

const SPS: usize = 480;
const ADDR: usize = 9;
const RED: usize = 6;
const CALL_B: usize = 11;
/// The longest read: a call-B frame's bytes.
pub type Bytes = ArrayVec<u8, CALL_B>;
pub type Connect = (String, String, bool, f64, usize);
pub type Frame = (usize, Bytes, f64, Option<Connect>);
pub type Hit = (usize, Connect, f64, usize);
pub type Plateau = (
    usize,
    usize,
    usize,
    bool,
    Bytes,
    usize,
    Option<u8>,
    Bytes,
    bool,
);

#[derive(Default)]
pub struct Record {
    pub result: Option<Connect>,
    pub start: Option<usize>,
    pub onsets: Lease<usize>,
    pub tried: Lease<usize>,
    pub onset_env: Lease<f64>,
    pub locks: Lease<(usize, bool, Lease<usize>, Lease<usize>)>,
    pub plateaus: Lease<Plateau>,
    pub sweeps: Lease<(Lease<usize>, Lease<Frame>)>,
    pub hits: Lease<Hit>,
}

pub struct Tones {
    pub bits: Lease<bool>,
    pub env: Lease<f64>,
}

impl Tones {
    pub async fn from_bank_work(
        bank: &mut MarkSpaceBank<'_, impl StreamPair>,
        sps: usize,
    ) -> Result<Self, &'static str> {
        let n = bank.len().saturating_add(1).saturating_sub(sps);
        let mut bits = lease(n);
        let mut env = lease(n);
        for offset in (0..n).step_by(1024) {
            let count = 1024.min(n - offset);
            let series = bank
                .read_work(
                    bank.support().start + offset as i64,
                    count + sps - 1,
                    sps,
                    false,
                    Readout::All,
                )
                .await?;
            for chunk in series.sums.chunks(256) {
                bits.extend(chunk.iter().map(|p| {
                    let power = |[re, im]: [f32; 2]| (re as f64).powi(2) + (im as f64).powi(2);
                    power(p[0]) > power(p[1])
                }));
                super::work::checkpoint().await;
            }
            for chunk in series.magnitudes.chunks(256) {
                env.extend(chunk.iter().map(|p| p[0] as f64 + p[1] as f64));
                super::work::checkpoint().await;
            }
        }
        Ok(Self { bits, env })
    }

    /// `audio` starts at the kernel's sample `first`.
    pub async fn prepare_work(
        audio: &[f32],
        first: i64,
        sps: usize,
        pair: [Frequency; 2],
        marks: &mut MarkSpace<'_, impl StreamPair>,
    ) -> Result<Self, &'static str> {
        if audio.len() <= MAX_SAMPLES {
            let mut bank = marks
                .bank_for_work(pair, 0, audio, first, 0..audio.len())
                .await?;
            return Self::from_bank_work(&mut bank, sps).await;
        }
        let n = audio.len().saturating_sub(sps - 1);
        let mut out = Self {
            bits: lease(n),
            env: lease(n),
        };
        let mut lo = 0;
        while lo < n {
            let hi = (lo + MAX_SAMPLES).min(audio.len());
            let mut bank = marks
                .bank_for_work(
                    pair,
                    lo as i64,
                    &audio[lo..hi],
                    first + lo as i64,
                    0..hi - lo,
                )
                .await?;
            let block = Self::from_bank_work(&mut bank, sps).await?;
            lo += block.bits.len();
            out.bits.extend_from_slice(&block.bits);
            out.env.extend_from_slice(&block.env);
        }
        Ok(out)
    }

    pub fn read(&self, start: usize, sps: usize, count: usize, invert: bool) -> Bytes {
        (0..count)
            .map(|i| {
                (0..8).fold(0, |v, k| {
                    v | (u8::from(self.bits[start + (i * 8 + k) * sps] ^ invert) << k)
                })
            })
            .collect()
    }
}

pub fn fixed_pair() -> [Frequency; 2] {
    [
        Frequency::new(1400, 1).unwrap(),
        Frequency::new(1600, 1).unwrap(),
    ]
}

pub fn rotate(raw: &[u8]) -> Bytes {
    raw.iter()
        .enumerate()
        .map(|(i, b)| (b >> 1) | ((raw.get(i + 1).unwrap_or(&0) & 1) << 7))
        .collect()
}

pub fn valid_char(b: u8) -> bool {
    b > 0x2c && b <= 0x5a
}

pub fn locked(t: &[u8]) -> bool {
    if !matches!(t[0], 0x55 | 0xaa) {
        return false;
    }
    let mut padding = false;
    t[2..].iter().all(|&b| {
        padding |= !valid_char(b);
        !padding || b == 0x0f
    })
}

pub fn onsets(tones: &Tones, sps: usize, limit: usize) -> Lease<usize> {
    let env = leased(tones.env.iter().step_by(sps / 4).copied());
    let peak = env.iter().copied().fold(0.0, f64::max);
    let mut out = lease(limit.max(1));
    if peak <= 0.0 {
        out.push(0);
        return out;
    }
    let mut edges = lease(env.len());
    edges.extend(
        (0..env.len()).filter(|&i| env[i] > 0.3 * peak && (i == 0 || env[i - 1] <= 0.3 * peak)),
    );
    edges.sort_by(|&a, &b| env[b].total_cmp(&env[a]));
    out.extend(edges.iter().take(limit).map(|i| i * (sps / 4)));
    if out.is_empty() {
        out.push(0);
    }
    out
}

pub fn classify(primary: u8, red: Option<u8>) -> (&'static str, u8) {
    if let Some(r) = red.filter(|&r| valid_char(r)) {
        if primary == r {
            return ("Normal", primary);
        }
        if primary == !r {
            return ("Longpath", r);
        }
    }
    ("Normal", primary)
}

pub fn decode(
    audio: &[f32],
    tones: Option<Tones>,
    arithmetic: Arithmetic,
) -> Result<Record, &'static str> {
    super::work::complete(decode_work(
        audio,
        tones,
        &mut MarkSpace::request(arithmetic),
    ))
}

pub async fn decode_work(
    audio: &[f32],
    tones: Option<Tones>,
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> Result<Record, &'static str> {
    let mut rec = Record::default();
    if audio.len() < SPS {
        return Ok(rec);
    }
    let tones = match tones {
        Some(t) => t,
        None => Tones::prepare_work(audio, 0, SPS, fixed_pair(), marks).await?,
    };
    rec.onset_env = leased(tones.env.iter().step_by(SPS / 4).copied());
    rec.onsets = onsets(&tones, SPS, 8);
    rec.tried = lease(rec.onsets.len());
    rec.locks = lease(64);
    rec.plateaus = lease(1024);
    for k in 0..rec.onsets.len() {
        let on = rec.onsets[k];
        rec.tried.push(on);
        for invert in [false, true] {
            let starts = on.saturating_sub(SPS)
                ..(on + 2 * SPS).min(tones.bits.len().saturating_sub(71 * SPS));
            let mut candidates = lease(starts.len());
            let mut good = lease(starts.len());
            for start in starts {
                if start % 64 == 0 {
                    super::work::checkpoint().await;
                }
                let sync = (0..8).fold(0, |v, k| {
                    v | (u8::from(tones.bits[start + (k + 1) * SPS] ^ invert) << k)
                });
                if !matches!(sync, 0x55 | 0xaa) {
                    continue;
                }
                super::p1_live_memory::trace_limit(candidates.len() + 1, 4096)?;
                candidates.push(start);
                let t = rotate(&tones.read(start, SPS, ADDR, invert));
                if locked(&t) {
                    good.push(start);
                }
            }
            super::p1_live_memory::trace_limit(rec.locks.len() + 1, 64)?;
            rec.locks.push((on, invert, candidates, good.clone()));
            let mut i = 0;
            while i < good.len() {
                super::work::checkpoint().await;
                let lo = good[i];
                while i + 1 < good.len() && good[i + 1] == good[i] + 1 {
                    i += 1;
                }
                let hi = good[i];
                i += 1;
                let start = (lo + hi) / 2;
                let t = rotate(&tones.read(start, SPS, ADDR, invert));
                let red_start = start + ADDR * 8 * SPS;
                let full = !t[2..].contains(&0x0f);
                let at = red_start + if full { SPS } else { 0 };
                let mut red = Bytes::new();
                let mut first = None;
                let mut eligible = !full;
                if at + RED * 8 * (SPS / 2) <= audio.len() {
                    let r = Tones::prepare_work(
                        &audio[at..at + RED * 8 * (SPS / 2)],
                        at as i64,
                        SPS / 2,
                        fixed_pair(),
                        marks,
                    )
                    .await?;
                    red = r.read(0, SPS / 2, RED, invert);
                    if full {
                        eligible = tones.bits[red_start] == invert
                            && red[1..] == t[2..1 + RED]
                            && valid_char(red[0])
                            && (t[1] == red[0] || t[1] == !red[0]);
                        first = Some(red[0]);
                    } else {
                        first = Some(rotate(&red)[0] >> 1);
                    }
                }
                let (variant, ch) = classify(t[1], first);
                let chars: Bytes = std::iter::once(ch)
                    .chain(t[2..].iter().copied().take_while(|&b| b != 0x0f))
                    .collect();
                let accepted = eligible && chars.iter().all(|&b| valid_char(b));
                super::p1_live_memory::trace_limit(rec.plateaus.len() + 1, 1024)?;
                rec.plateaus
                    .push((lo, hi, start, invert, t, red_start, first, red, accepted));
                if accepted {
                    rec.result = Some((
                        variant.into(),
                        std::str::from_utf8(&chars).unwrap().to_owned(),
                        invert,
                        0.0,
                        0,
                    ));
                    rec.start = Some(start);
                    return Ok(rec);
                }
            }
        }
    }
    Ok(rec)
}

pub fn call_b_address(b: &[u8]) -> Option<String> {
    let v = b[..6]
        .iter()
        .enumerate()
        .fold(0u64, |v, (k, &b)| v | ((b as u64) << (8 * k)));
    let mut chars = ArrayVec::<u8, 8>::new();
    for k in 0..8 {
        let c = ((v >> (6 * k)) & 0x3f) as u8 + 0x20;
        if c == 0x20 {
            break;
        }
        if !valid_char(c) {
            return None;
        }
        chars.push(c);
    }
    if chars.is_empty() {
        None
    } else {
        std::str::from_utf8(&chars).ok().map(str::to_owned)
    }
}

pub fn call_b_slot(raw: &[u8]) -> Option<Connect> {
    for (mask, variant) in [
        (0, "Robust"),
        (0x55, "FreeSignalNormal"),
        (0x0f, "FreeSignalEncrypted"),
    ] {
        for inverted in [false, true] {
            let a = |i: usize| raw[i] ^ mask ^ if inverted { 0xff } else { 0 };
            let b = [
                a(0) ^ a(6),
                a(1) ^ a(7),
                a(2) ^ a(8),
                a(3) ^ a(9),
                a(4) ^ a(6),
                a(5) ^ a(7),
                !a(6),
                !a(7),
            ];
            let mut crc = 0xffffu16;
            for byte in b {
                crc ^= byte as u16;
                for _ in 0..8 {
                    crc = (crc >> 1) ^ if crc & 1 != 0 { 0x8408 } else { 0 };
                }
            }
            if crc == 0xf0b8 {
                if let Some(call) = call_b_address(&b) {
                    return Some((variant.into(), call, inverted, 0.0, 0));
                }
            }
        }
    }
    None
}

pub fn call_b_frames(tones: &Tones) -> (Lease<usize>, Lease<Frame>) {
    super::work::complete(call_b_frames_work(tones)).unwrap()
}

pub async fn call_b_frames_work(
    tones: &Tones,
) -> Result<(Lease<usize>, Lease<Frame>), &'static str> {
    let n = tones.bits.len().saturating_sub((CALL_B * 8 - 1) * SPS);
    let keep = |start: usize| {
        [(6, 8, true), (7, 9, true), (6, 10, false)]
            .iter()
            .all(|&(i, j, complement)| {
                (0..8).all(|k| {
                    (tones.bits[start + (i * 8 + k) * SPS] ^ tones.bits[start + (j * 8 + k) * SPS])
                        == complement
                })
            })
    };
    let mut count = 0;
    for start in 0..n {
        count += usize::from(keep(start));
        if start % 64 == 0 {
            super::work::checkpoint().await;
        }
    }
    super::p1_live_memory::trace_limit(count, 4096)?;
    let mut starts = lease(count);
    for start in 0..n {
        if keep(start) {
            starts.push(start);
        }
        if start % 64 == 0 {
            super::work::checkpoint().await;
        }
    }
    let mut frames = lease(starts.len());
    for &start in &starts {
        super::work::checkpoint().await;
        let raw = tones.read(start, SPS, CALL_B, false);
        let energy = (0..CALL_B * 8)
            .map(|i| tones.env[start + i * SPS])
            .sum::<f64>()
            / (CALL_B * 8) as f64;
        let cn = call_b_slot(&raw);
        frames.push((start, raw, energy, cn));
    }
    Ok((starts, frames))
}

pub fn scan(
    audio: &[f32],
    tones: Option<Tones>,
    pairs: &[[Frequency; 2]],
    arithmetic: Arithmetic,
) -> Result<Record, &'static str> {
    super::work::complete(scan_work(audio, tones, pairs, arithmetic))
}

pub async fn scan_work(
    audio: &[f32],
    tones: Option<Tones>,
    pairs: &[[Frequency; 2]],
    arithmetic: Arithmetic,
) -> Result<Record, &'static str> {
    let mut rec = Record::default();
    let sweeps = if tones.is_some() { 1 } else { pairs.len() };
    rec.sweeps = lease(sweeps);
    for i in 0..sweeps {
        let prepared;
        let t = if let Some(ref t) = tones {
            t
        } else {
            prepared =
                Tones::prepare_work(audio, 0, SPS, pairs[i], &mut MarkSpace::request(arithmetic))
                    .await?;
            &prepared
        };
        let (starts, frames) = call_b_frames_work(t).await?;
        for (start, _, energy, cn) in &frames {
            if let Some(cn) = cn {
                super::work::push(&mut rec.hits, (*start, cn.clone(), *energy, i)).await;
            }
        }
        rec.sweeps.push((starts, frames));
    }
    rec.hits = merge_work(rec.hits).await;
    if let Some(h) = rec.hits.first() {
        rec.start = Some(h.0);
        rec.result = Some(h.1.clone());
    }
    Ok(rec)
}

pub fn merge(hits: Vec<Hit>) -> Lease<Hit> {
    super::work::complete(merge_work(hits.into()))
}
async fn merge_work(mut hits: Lease<Hit>) -> Lease<Hit> {
    super::work::sort(&mut hits, |a, b| a.0.cmp(&b.0)).await;
    let mut out: Lease<Hit> = lease(hits.len());
    for h in hits.drain(..) {
        super::work::checkpoint().await;
        if let Some(last) = out.last_mut() {
            if h.0 as f64 / 48000.0 - last.0 as f64 / 48000.0 < CALL_B as f64 * 8.0 / 100.0 {
                if h.2 > last.2 {
                    *last = h;
                }
                continue;
            }
        }
        out.push(h);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_senses_crc_and_rotate() {
        let raw = [
            0x1c, 0x5d, 0xdb, 0xa5, 0x07, 0x32, 0xb7, 0x68, 0x48, 0x97, 0xb7,
        ];
        for (mask, variant) in [
            (0, "Robust"),
            (0x55, "FreeSignalNormal"),
            (0x0f, "FreeSignalEncrypted"),
        ] {
            for sense in [false, true] {
                let bytes: Vec<_> = raw
                    .map(|b| b ^ mask ^ if sense { 0xff } else { 0 })
                    .to_vec();
                let result = call_b_slot(&bytes).unwrap();
                assert_eq!(
                    (result.0.as_str(), result.1.as_str(), result.2),
                    (variant, "K6SDR", sense)
                );
                for k in 0..8 {
                    let mut damaged = bytes.clone();
                    damaged[k] ^= 1;
                    assert!(call_b_slot(&damaged).is_none());
                }
            }
        }
        assert_eq!(rotate(&[1, 3, 0xff]).as_slice(), [0x80, 0x81, 0x7f]);
        assert!(locked(&[0x55, 0, b'A', 0x0f, 0x0f]));
        assert!(!locked(&[0x55, 0, b'A', 0x0f, b'B']));
        assert_eq!(classify(!b'A', Some(b'A')), ("Longpath", b'A'));
        assert_eq!(classify(b'A', None), ("Normal", b'A'));
    }

    #[test]
    fn stable_onsets_and_strict_merge() {
        let tones = Tones {
            bits: vec![false; 16].into(),
            env: vec![0., 4., 0., 4., 0., 3.].into(),
        };
        assert_eq!(onsets(&tones, 4, 8).as_slice(), [1, 3, 5]);
        assert_eq!(onsets(&tones, 4, 2).as_slice(), [1, 3]);
        let cn = ("Robust".into(), "K6SDR".into(), false, 0., 0);
        let hit = |start, energy, sweep| (start, cn.clone(), energy, sweep);
        let out = merge(vec![
            hit(0, 1., 0),
            hit(0, 1., 1),
            hit(1, 1., 0),
            hit(2, 2., 0),
            hit(42242, 1., 0),
        ]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, 2);
        assert_eq!(out[1].0, 42242);
        assert_eq!(merge(vec![hit(0, 1., 0), hit(0, 1., 1)])[0].3, 0);
    }
}
