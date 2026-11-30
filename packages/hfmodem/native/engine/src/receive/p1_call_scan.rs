// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use super::coordinates::Frequency;
use super::p1_connect::{Connect, Tones};
use super::p1_tones::Arithmetic;
use super::spectral::FftCache;
use super::work::{Lease, lease};
use arrayvec::ArrayVec;

const SPS: usize = 480;
const PHASES: usize = 8;
const HOP: usize = SPS / PHASES;
const CALL_N: usize = 9 * 8 * 480 + 6 * 8 * 240;
const CALL_B_N: usize = 11 * 8 * SPS;
const OFFSETS: usize = 11;
pub type Hit = (usize, usize, &'static str, bool, usize, usize);
pub type Line = (usize, i64, usize, i64, Lease<f64>);

#[derive(Default)]
pub struct Record {
    pub hits: Lease<Hit>,
    pub bursts: Lease<Lease<Hit>>,
    pub best: Lease<Hit>,
    pub energies: Lease<Lease<f64>>,
    pub plateau: Lease<Lease<usize>>,
    pub lines: Lease<Line>,
    pub envs: Lease<Lease<f64>>,
    pub bits: Lease<Lease<u8>>,
    pub result: Lease<(usize, Connect)>,
}

pub fn call_images(call: &str) -> Result<(Vec<u8>, Vec<u8>), &'static str> {
    let text = call.as_bytes();
    if !(1..=8).contains(&text.len()) || text.iter().any(|&b| !(0x2d..=0x5a).contains(&b)) {
        return Err("invalid called-station address");
    }
    let mut packed = 0u64;
    for k in 0..8 {
        let at = k % (text.len() + 1);
        let ch = if at == text.len() { b' ' } else { text[at] };
        packed |= ((ch - 0x20) as u64) << (6 * k);
    }
    let mut row = packed.to_le_bytes();
    let crc = super::crc::Variant::X25.checksum(&row[..6], false);
    row[6..].copy_from_slice(&crc.to_le_bytes());
    let [a, b, c, d, e, f, g, h] = row;
    let robust = vec![
        a ^ !g,
        b ^ !h,
        c ^ g,
        d ^ h,
        e ^ !g,
        f ^ !h,
        !g,
        !h,
        g,
        h,
        !g,
    ];
    let mut normal = vec![0x55];
    normal.extend_from_slice(text);
    if text.len() < 8 {
        normal.push(0x0f);
    }
    Ok((robust, normal))
}

fn bits(data: &[u8]) -> ArrayVec<bool, { 11 * 8 }> {
    data.iter()
        .flat_map(|b| (0..8).map(move |k| b & (1 << k) != 0))
        .collect()
}

fn normal_hit(x: &[bool], image: &[bool], n: usize) -> Option<(bool, bool)> {
    let distance = |lo, hi| (lo..hi).filter(|&i| x[i * PHASES] != image[i]).count();
    let sync = distance(0, 8);
    let first = distance(8, 16);
    let rest = distance(16, 8 + 8 * n);
    let (term, alt) = if n < 8 {
        let lo = image.len() - 8;
        (
            distance(lo, image.len()),
            (lo..image.len())
                .filter(|&i| x[i * PHASES] != ((i - lo) % 2 == 0))
                .count(),
        )
    } else {
        (0, 0)
    };
    let plain = sync == 0 && rest == 0 && (term == 0 || alt == 0);
    let flipped = sync == 8 && rest == 8 * (n - 1) && (term == 8 || alt == 8);
    ((plain || flipped) && (first == 0 || first == 8)).then_some(((first == 8) ^ flipped, flipped))
}

pub fn line_offset(frame: &[f32], near: f64, fft: &mut FftCache) -> Result<Line, &'static str> {
    super::work::complete(line_offset_work(frame, near, fft))
}

pub async fn line_offset_work(
    frame: &[f32],
    near: f64,
    fft: &mut FftCache,
) -> Result<Line, &'static str> {
    let x = super::work::collect(frame.iter().map(|&v| v as f64)).await;
    let power = fft.spectrum_work(&x, 8 * 48000).await?.power;
    let lo = ((near - 75.0) * 8.0).round_ties_even() as i64;
    let hi = ((near + 75.0) * 8.0).round_ties_even() as i64;
    let pair = super::work::leased(
        (lo..=hi).map(|s| power[(1400 * 8 + s) as usize] + power[(1600 * 8 + s) as usize]),
    );
    let mut argmax = 0;
    for i in 1..pair.len() {
        if pair[i] > pair[argmax] {
            argmax = i;
        }
    }
    Ok((frame.len(), lo, argmax, lo + argmax as i64, pair))
}

pub fn search(
    audio: &[f32],
    call: &str,
    robust: &[u8],
    normal: &[u8],
    strict: bool,
    arithmetic: Arithmetic,
) -> Result<Record, &'static str> {
    super::work::complete(search_work(audio, call, robust, normal, strict, arithmetic))
}

pub async fn search_work(
    audio: &[f32],
    call: &str,
    robust: &[u8],
    normal: &[u8],
    strict: bool,
    arithmetic: Arithmetic,
) -> Result<Record, &'static str> {
    let n = call.len();
    if !(1..=8).contains(&n) || robust.len() != 11 || normal.len() != (n + 2).min(9) {
        return Err("invalid called-station images");
    }
    let images = [bits(robust), bits(normal)];
    let thr = if strict { 6 } else { 15 };
    let mut rec = Record {
        envs: lease(OFFSETS),
        bits: lease(OFFSETS),
        ..Record::default()
    };
    for o in 0..OFFSETS {
        let offset = -250 + 50 * o as i64;
        let tones = Tones::prepare_work(
            audio,
            0,
            SPS,
            [
                Frequency::new(1400 + offset, 1)?,
                Frequency::new(1600 + offset, 1)?,
            ],
            // The design keeps the call scan's eleven pairs per request.
            &mut super::p1_tones::MarkSpace::request(arithmetic),
        )
        .await?;
        let g = super::work::collect(tones.bits.iter().step_by(HOP).copied()).await;
        rec.bits
            .push(super::work::collect(g.iter().map(|&b| u8::from(b))).await);
        rec.envs
            .push(super::work::collect(tones.env.iter().step_by(HOP).copied()).await);
        for (variant, image) in images.iter().enumerate() {
            let span = (image.len() - 1) * PHASES + 1;
            if g.len() < span {
                continue;
            }
            for k in 0..=g.len() - span {
                if k % 16 == 0 {
                    super::work::checkpoint().await;
                }
                let found = if variant == 0 {
                    let d = image
                        .iter()
                        .enumerate()
                        .filter(|&(i, b)| g[k + i * PHASES] != *b)
                        .count();
                    (d <= thr || d >= image.len() - thr).then_some((
                        "Robust",
                        d > image.len() / 2,
                        d.min(image.len() - d),
                        CALL_B_N,
                    ))
                } else {
                    normal_hit(&g[k..k + span], image, n).map(|(longpath, flipped)| {
                        (
                            if longpath { "Longpath" } else { "Normal" },
                            flipped,
                            0,
                            CALL_N,
                        )
                    })
                };
                if let Some((variant, inverted, errors, frame_n)) = found {
                    super::p1_live_memory::trace_limit(rec.hits.len() + 1, 1024)?;
                    super::work::push(&mut rec.hits, (k, o, variant, inverted, errors, frame_n))
                        .await;
                }
            }
        }
    }
    let mut ordered = super::work::collect(rec.hits.iter().cloned()).await;
    super::work::sort(&mut ordered, |a, b| a.0.cmp(&b.0)).await;
    for h in ordered.drain(..) {
        super::work::checkpoint().await;
        if rec
            .bursts
            .last()
            .is_none_or(|b| (h.0 - b[0].0) * HOP >= CALL_B_N / 2)
        {
            super::work::push(&mut rec.bursts, Lease::default()).await;
        }
        super::work::push(rec.bursts.last_mut().unwrap(), h).await;
    }
    let mut fft = FftCache::default();
    let bursts = rec.bursts.len();
    rec.result = lease(bursts);
    rec.best = lease(bursts);
    rec.energies = lease(bursts);
    rec.plateau = lease(bursts);
    rec.lines = lease(bursts);
    for burst in &rec.bursts {
        super::work::checkpoint().await;
        let energy = super::work::collect(burst.iter().map(|h| {
            let env = &rec.envs[h.1];
            let e = env[h.0..(h.0 + 87 * PHASES + 1).min(env.len())]
                .iter()
                .step_by(PHASES);
            let n = e.len();
            if n == 0 {
                0.0
            } else {
                e.sum::<f64>() / n as f64
            }
        }))
        .await;
        let mut winner = 0;
        for i in 1..burst.len() {
            if i % 128 == 127 {
                super::work::checkpoint().await;
            }
            if burst[i].4 < burst[winner].4
                || (burst[i].4 == burst[winner].4 && energy[i] > energy[winner])
            {
                winner = i;
            }
        }
        let best = &burst[winner];
        // A lease holds owned values, so each hit becomes whether it is on the
        // plateau and its frame.
        let on = burst.iter().map(|h| {
            (
                (h.1, &h.2, h.3, h.4) == (best.1, &best.2, best.3, best.4),
                h.0,
            )
        });
        let plateau_hits = super::work::filter_collect(on, |&(on, _)| on).await;
        let plateau = super::work::collect(plateau_hits.iter().map(|h| h.1)).await;
        let k = (plateau.iter().min().unwrap() + plateau.iter().max().unwrap()) / 2;
        let start = k * HOP;
        let line = line_offset_work(
            &audio[start..(start + best.5).min(audio.len())],
            (-250 + 50 * best.1 as i64) as f64,
            &mut fft,
        )
        .await?;
        let offset = (line.3 as f64 / 8.0 * 10.0).round_ties_even() / 10.0;
        rec.result.push((
            start + best.5,
            (best.2.into(), call.into(), best.3, offset, best.4),
        ));
        rec.best.push(best.clone());
        rec.energies.push(energy);
        rec.plateau.push(plateau);
        rec.lines.push(line);
    }
    Ok(rec)
}
