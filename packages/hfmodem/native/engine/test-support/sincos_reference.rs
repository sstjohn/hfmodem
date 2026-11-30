// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::f64::consts::TAU;

pub fn angles() -> impl Iterator<Item = f64> {
    let hann = 2 * 960 * 959;
    let fft = [960usize, 1024, 1920, 2048, 4800, 48000]
        .into_iter()
        .flat_map(|n| (0..2 * n).map(move |i| -TAU * (i as f64 / 2.0) / n as f64));
    (0..hann)
        .map(move |p| -TAU * (p as f64 / hann as f64))
        .chain(fft)
}
