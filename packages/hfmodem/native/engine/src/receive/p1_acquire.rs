// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use super::work::{Lease, lease};
use super::{analytic, spectral::FftCache};
use arrayvec::ArrayVec;
use std::f64::consts::PI;

const FS: f64 = 48000.0;
const STEP: usize = 480;
const BITS: usize = 12;
const ALPHABET: [(usize, u16); 2] = [(0, 0x4d5), (3, 0xd2c)];

pub struct Acquisition {
    pub support: (i64, i64),
    pub trace: Option<analytic::Trace>,
    pub trials: Lease<(usize, ArrayVec<u8, BITS>)>,
    pub result: Option<(usize, usize, u8)>,
}

fn sample(value: f64) -> Result<i64, &'static str> {
    if !value.is_finite() || value.abs() >= (i64::MAX / 4) as f64 {
        return Err("timing parameters must be finite and sample indices must fit i64");
    }
    Ok(value as i64)
}

pub fn acquire_support(
    length: usize,
    t0: f64,
    dur: f64,
    span: f64,
) -> Result<((i64, i64), bool), &'static str> {
    let lo = sample((t0 - 0.004) * FS)?;
    let hi = sample((t0 + dur + span + 0.02) * FS)?.min(length as i64);
    let minimum = sample((dur + 0.004) * FS)?;
    let consumed = lo >= 0 && hi - lo >= minimum;
    if consumed && (hi < lo || lo > length as i64) {
        return Err("invalid finite-window support");
    }
    Ok(((lo, hi), consumed))
}

pub fn acquire(
    cache: &mut FftCache,
    audio: Option<&[f64]>,
    support: (i64, i64),
    span: f64,
    hop: f64,
) -> Result<Acquisition, &'static str> {
    let stop = sample(span * FS)?;
    let hop = sample(hop * FS)?.max(1) as usize;
    let mut record = Acquisition {
        support,
        trace: None,
        trials: Lease::default(),
        result: None,
    };
    let Some(audio) = audio else {
        return Ok(record);
    };
    let trace = analytic::window_trace(cache, audio)?;
    for off in (0..stop.max(0) as usize).step_by(hop) {
        let bits: ArrayVec<u8, BITS> = (0..BITS)
            .map(|j| off + STEP / 2 + j * STEP)
            .take_while(|&i| i < trace.frequency.len())
            .map(|i| u8::from(trace.frequency[i] < 1500.0))
            .collect();
        let complete = bits.len() == BITS;
        let word = bits
            .iter()
            .enumerate()
            .fold(0u16, |w, (j, &b)| w | ((b as u16) << j));
        record.trials.push((off, bits));
        if !complete {
            break;
        }
        for sense in 0..=1 {
            for (index, expected) in ALPHABET {
                if word ^ (0xfff * sense as u16) == expected {
                    record.result = Some((index, off, sense));
                    break;
                }
            }
            if record.result.is_some() {
                break;
            }
        }
        if record.result.is_some() {
            break;
        }
    }
    record.trace = Some(trace);
    Ok(record)
}

pub async fn acquire_work(
    cache: &mut FftCache,
    audio: Option<&[f64]>,
    support: (i64, i64),
    span: f64,
    hop: f64,
) -> Result<Acquisition, &'static str> {
    let stop = sample(span * FS)?;
    let hop = sample(hop * FS)?.max(1) as usize;
    let mut record = Acquisition {
        support,
        trace: None,
        trials: Lease::default(),
        result: None,
    };
    let Some(audio) = audio else {
        return Ok(record);
    };
    let trace = analytic::window_trace_work(cache, audio).await?;
    record.trials = lease(
        (stop.max(0) as usize)
            .min(trace.frequency.len())
            .div_ceil(hop)
            + 1,
    );
    for off in (0..stop.max(0) as usize).step_by(hop) {
        super::work::checkpoint().await;
        let bits: ArrayVec<u8, BITS> = (0..BITS)
            .map(|j| off + STEP / 2 + j * STEP)
            .take_while(|&i| i < trace.frequency.len())
            .map(|i| u8::from(trace.frequency[i] < 1500.0))
            .collect();
        let complete = bits.len() == BITS;
        let word = bits
            .iter()
            .enumerate()
            .fold(0u16, |w, (j, &b)| w | ((b as u16) << j));
        record.trials.push((off, bits));
        if !complete {
            break;
        }
        for sense in 0..=1 {
            for (index, expected) in ALPHABET {
                if word ^ (0xfff * sense as u16) == expected {
                    record.result = Some((index, off, sense));
                    break;
                }
            }
            if record.result.is_some() {
                break;
            }
        }
        if record.result.is_some() {
            break;
        }
    }
    record.trace = Some(trace);
    Ok(record)
}

pub struct Timing {
    pub support: (i64, i64),
    pub origin: i64,
    pub trace: Option<analytic::Trace>,
    pub edges: Lease<usize>,
    pub gated_edges: Lease<usize>,
    pub result: Option<f64>,
}

pub fn timing_support(length: usize, t0: f64) -> Result<((i64, i64), bool), &'static str> {
    let step = 0.010 * FS;
    let span = BITS as f64 * step;
    let lo = sample(t0 * FS - 3.0 * step)?.max(0);
    let hi = sample(t0 * FS + span + 3.0 * step)?.min(length as i64);
    Ok(((lo, hi), (hi - lo) as f64 >= span))
}

pub fn time_dev(
    cache: &mut FftCache,
    audio: Option<&[f64]>,
    support: (i64, i64),
    t0: f64,
) -> Result<Timing, &'static str> {
    let step = 0.010 * FS;
    let (lo, _) = support;
    let mut record = Timing {
        support,
        origin: sample(t0 * FS)? - lo,
        trace: None,
        edges: Lease::default(),
        gated_edges: Lease::default(),
        result: None,
    };
    let Some(audio) = audio else {
        return Ok(record);
    };
    let Some(trace) = analytic::cs_trace(cache, audio, 0, audio.len() as i64)? else {
        return Ok(record);
    };
    let floor = 0.4 * trace.envelope.iter().copied().fold(0.0, f64::max);
    record.edges = super::work::leased(
        trace
            .decisions
            .windows(2)
            .enumerate()
            .filter_map(|(i, w)| (w[0] != w[1]).then_some(i + 1)),
    );
    record.gated_edges = super::work::leased(
        record
            .edges
            .iter()
            .copied()
            .filter(|&i| trace.envelope[i] > floor),
    );
    if !record.gated_edges.is_empty() {
        let (mut re, mut im) = (0.0, 0.0);
        for &edge in &record.gated_edges {
            let angle = 2.0 * PI * (edge as i64 - record.origin) as f64 * (1.0 / step);
            let (sin, cos) = super::sincos::sin_cos(angle);
            re += cos;
            im += sin;
        }
        let n = record.gated_edges.len() as f64;
        record.result = Some((im / n).atan2(re / n) / (2.0 * PI) * step / FS);
    }
    record.trace = Some(trace);
    Ok(record)
}

pub async fn time_dev_work(
    cache: &mut FftCache,
    audio: Option<&[f64]>,
    support: (i64, i64),
    t0: f64,
) -> Result<Timing, &'static str> {
    let step = 0.010 * FS;
    let (lo, _) = support;
    let mut record = Timing {
        support,
        origin: sample(t0 * FS)? - lo,
        trace: None,
        edges: Lease::default(),
        gated_edges: Lease::default(),
        result: None,
    };
    let Some(audio) = audio else {
        return Ok(record);
    };
    let Some(trace) = analytic::cs_trace_work(cache, audio, 0, audio.len() as i64).await? else {
        return Ok(record);
    };
    let mut maximum = 0.0f64;
    for chunk in trace.envelope.chunks(128) {
        maximum = chunk.iter().copied().fold(maximum, f64::max);
        super::work::checkpoint().await;
    }
    let floor = 0.4 * maximum;
    // A lease holds owned values, so each pair becomes whether it changed.
    let changed = trace.decisions.windows(2).map(|w| w[0] != w[1]);
    let edges = super::work::filter_collect(changed.enumerate(), |&(_, c)| c).await;
    record.edges = super::work::collect(edges.iter().map(|(i, _)| i + 1)).await;
    record.gated_edges =
        super::work::filter_collect(record.edges.iter().copied(), |&i| trace.envelope[i] > floor)
            .await;
    if !record.gated_edges.is_empty() {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &edge) in record.gated_edges.iter().enumerate() {
            let angle = 2.0 * PI * (edge as i64 - record.origin) as f64 * (1.0 / step);
            let (sin, cos) = super::sincos::sin_cos(angle);
            re += cos;
            im += sin;
            if i % 128 == 127 {
                super::work::checkpoint().await;
            }
        }
        let n = record.gated_edges.len() as f64;
        record.result = Some((im / n).atan2(re / n) / (2.0 * PI) * step / FS);
    }
    record.trace = Some(trace);
    Ok(record)
}
