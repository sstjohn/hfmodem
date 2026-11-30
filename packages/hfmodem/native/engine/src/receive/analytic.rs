// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use super::spectral::FftCache;
use super::work::{Lease, lease};
use rustfft::num_complex::Complex64;
use std::f64::consts::PI;

pub const PADLEN: usize = 27;
// SciPy 1.18.1 butter(4, [1200/24000, 1800/24000], btype="band") and lfilter_zi.
pub const B: [f64; 9] = [
    f64::from_bits(0x3ec20a4faa9f1459),
    f64::from_bits(0x0000000000000000),
    f64::from_bits(0xbee20a4faa9f1459),
    f64::from_bits(0x0000000000000000),
    f64::from_bits(0x3eeb0f777fee9e86),
    f64::from_bits(0x0000000000000000),
    f64::from_bits(0xbee20a4faa9f1459),
    f64::from_bits(0x0000000000000000),
    f64::from_bits(0x3ec20a4faa9f1459),
];
pub const A: [f64; 9] = [
    f64::from_bits(0x3ff0000000000000),
    f64::from_bits(0xc01e9a89733fd5d8),
    f64::from_bits(0x4039c03444fa6c94),
    f64::from_bits(0xc048e5affa3607fe),
    f64::from_bits(0x404e40791e9d3bdd),
    f64::from_bits(0xc047a6c5d97582e5),
    f64::from_bits(0x40373d072debf701),
    f64::from_bits(0xc01a3c71e4c529be),
    f64::from_bits(0x3fea0f9d2abcf510),
];
pub const ZI: [f64; 8] = [
    f64::from_bits(0xbec20a4faa95f9a6),
    f64::from_bits(0xbec20a4faadba178),
    f64::from_bits(0x3edb0f778045905e),
    f64::from_bits(0x3edb0f777f62e4f8),
    f64::from_bits(0xbedb0f777f66ecc2),
    f64::from_bits(0xbedb0f77803e40b0),
    f64::from_bits(0x3ec20a4faad36137),
    f64::from_bits(0x3ec20a4faa97aa3b),
];

async fn lfilter_work(x: &mut [f64]) {
    let mut state = ZI.map(|v| v * x[0]);
    for (at, value) in x.iter_mut().enumerate() {
        let sample = *value;
        // Explicit fusion defines the native identity; SciPy rounding varies by platform.
        let output = sample.mul_add(B[0], state[0]);
        for i in 0..7 {
            state[i] = (-output).mul_add(A[i + 1], sample.mul_add(B[i + 1], state[i + 1]));
        }
        state[7] = sample.mul_add(B[8], -(A[8] * output));
        *value = output;
        if at % 128 == 127 {
            super::work::checkpoint().await;
        }
    }
}

pub fn filtfilt(x: &[f64]) -> Result<Vec<f64>, &'static str> {
    super::work::complete(filtfilt_work(x)).map(Lease::into_vec)
}

pub async fn filtfilt_work(x: &[f64]) -> Result<Lease<f64>, &'static str> {
    if x.len() <= PADLEN {
        return Err("The length of the input vector x must be greater than padlen, which is 27.");
    }
    let mut extended = lease(x.len() + 2 * PADLEN);
    extended.extend((1..=PADLEN).rev().map(|i| 2.0 * x[0] - x[i]));
    for chunk in x.chunks(128) {
        extended.extend_from_slice(chunk);
        super::work::checkpoint().await;
    }
    extended.extend(
        (x.len() - PADLEN - 1..x.len() - 1)
            .rev()
            .map(|i| 2.0 * x[x.len() - 1] - x[i]),
    );
    lfilter_work(&mut extended).await;
    super::work::reverse(&mut extended).await;
    lfilter_work(&mut extended).await;
    super::work::reverse(&mut extended).await;
    Ok(super::work::collect(extended[PADLEN..PADLEN + x.len()].iter().copied()).await)
}

pub fn hilbert(cache: &mut FftCache, x: &[f64]) -> Result<Vec<Complex64>, &'static str> {
    if x.is_empty() {
        return Err("N must be positive.");
    }
    let n = x.len();
    let mut z: Vec<_> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    cache.transform(&mut z, false);
    for (i, value) in z.iter_mut().enumerate() {
        let h = if i == 0 || (n % 2 == 0 && i == n / 2) {
            1.0
        } else if i < n.div_ceil(2) {
            2.0
        } else {
            0.0
        };
        *value *= h;
    }
    cache.transform(&mut z, true);
    for value in &mut z {
        *value *= 1.0 / n as f64;
    }
    Ok(z)
}

pub async fn hilbert_work(
    cache: &mut FftCache,
    x: &[f64],
) -> Result<Lease<Complex64>, &'static str> {
    if x.is_empty() {
        return Err("N must be positive.");
    }
    let n = x.len();
    let mut z = super::work::collect(x.iter().map(|&v| Complex64::new(v, 0.0))).await;
    super::work::checkpoint().await;
    cache.transform_work(&mut z, false).await;
    super::work::checkpoint().await;
    for (i, value) in z.iter_mut().enumerate() {
        let h = if i == 0 || (n % 2 == 0 && i == n / 2) {
            1.0
        } else if i < n.div_ceil(2) {
            2.0
        } else {
            0.0
        };
        *value *= h;
        if i % 256 == 255 {
            super::work::checkpoint().await;
        }
    }
    super::work::checkpoint().await;
    cache.transform_work(&mut z, true).await;
    super::work::checkpoint().await;
    for chunk in z.chunks_mut(128) {
        for value in chunk {
            *value *= 1.0 / n as f64;
        }
        super::work::checkpoint().await;
    }
    Ok(z)
}

pub fn unwrap(phase: &[f64]) -> Vec<f64> {
    super::work::complete(unwrap_work(phase)).into_vec()
}

pub async fn unwrap_work(phase: &[f64]) -> Lease<f64> {
    let mut result = super::work::collect(phase.iter().copied()).await;
    let mut correction = 0.0;
    for i in 1..phase.len() {
        let dd = phase[i] - phase[i - 1];
        let mut ddmod = (dd + PI) % (2.0 * PI);
        if ddmod < 0.0 {
            ddmod += 2.0 * PI;
        }
        ddmod -= PI;
        if ddmod == -PI && dd > 0.0 {
            ddmod = PI;
        }
        let adjust = if dd.abs() < PI { 0.0 } else { ddmod - dd };
        correction += adjust;
        result[i] = phase[i] + correction;
        if i % 128 == 127 {
            super::work::checkpoint().await;
        }
    }
    result
}

pub fn moving_average(x: &[f64], k: usize) -> Result<Vec<f64>, &'static str> {
    super::work::complete(moving_average_work(x, k)).map(Lease::into_vec)
}

pub async fn moving_average_work(x: &[f64], k: usize) -> Result<Lease<f64>, &'static str> {
    if x.is_empty() || k == 0 {
        return Err("convolution operands must not be empty");
    }
    let length = x.len().max(k);
    let start = (x.len().min(k) - 1) / 2;
    let weight = 1.0 / k as f64;
    let mut out = lease(length);
    for i in start..start + length {
        let lo = (i + 1).saturating_sub(k);
        let hi = x.len().min(i + 1);
        out.push(x[lo..hi].iter().rev().fold(0.0, |sum, v| sum + v * weight));
        if i % 64 == 63 {
            super::work::checkpoint().await;
        }
    }
    Ok(out)
}

pub struct Trace {
    pub decisions: Lease<u8>,
    pub envelope: Lease<f64>,
    pub frequency: Lease<f64>,
}

pub fn cs_trace(
    cache: &mut FftCache,
    audio: &[f64],
    lo: i64,
    hi: i64,
) -> Result<Option<Trace>, &'static str> {
    if lo < 0 || hi > audio.len() as i64 || hi.saturating_sub(lo) < 192 {
        return Ok(None);
    }
    Ok(Some(window_trace(cache, &audio[lo as usize..hi as usize])?))
}

pub async fn cs_trace_work(
    cache: &mut FftCache,
    audio: &[f64],
    lo: i64,
    hi: i64,
) -> Result<Option<Trace>, &'static str> {
    if lo < 0 || hi > audio.len() as i64 || hi.saturating_sub(lo) < 192 {
        return Ok(None);
    }
    Ok(Some(
        window_trace_work(cache, &audio[lo as usize..hi as usize]).await?,
    ))
}

pub fn window_trace(cache: &mut FftCache, audio: &[f64]) -> Result<Trace, &'static str> {
    let filtered = filtfilt(audio)?;
    let z = hilbert(cache, &filtered)?;
    let phase = unwrap(&z.iter().map(|v| v.im.atan2(v.re)).collect::<Vec<_>>());
    let frequency: Vec<_> = phase
        .windows(2)
        .map(|v| (v[1] - v[0]) / (2.0 * PI) * 48000.0)
        .collect();
    let frequency = moving_average(&frequency, 72)?;
    let decisions = super::work::leased(frequency.iter().map(|&f| u8::from(f > 1500.0)));
    let envelope = super::work::leased(z.iter().take(frequency.len()).map(|v| v.re.hypot(v.im)));
    Ok(Trace {
        decisions,
        envelope,
        frequency: frequency.into(),
    })
}

pub async fn window_trace_work(cache: &mut FftCache, audio: &[f64]) -> Result<Trace, &'static str> {
    let filtered = filtfilt_work(audio).await?;
    let z = hilbert_work(cache, &filtered).await?;
    drop(filtered);
    let angles = super::work::collect(z.iter().map(|v| v.im.atan2(v.re))).await;
    let phase = unwrap_work(&angles).await;
    drop(angles);
    let frequency = super::work::collect(
        phase
            .windows(2)
            .map(|v| (v[1] - v[0]) / (2.0 * PI) * 48000.0),
    )
    .await;
    drop(phase);
    let frequency = moving_average_work(&frequency, 72).await?;
    let decisions = super::work::collect(frequency.iter().map(|&f| u8::from(f > 1500.0))).await;
    let envelope =
        super::work::collect(z.iter().take(frequency.len()).map(|v| v.re.hypot(v.im))).await;
    Ok(Trace {
        decisions,
        envelope,
        frequency,
    })
}
