// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

// WHY: Measured cross-platform spread is <=5.5e-15 of L2 on the two CPUs sampled (Apple M-series, x86-64);
// 1e-9 leaves room for machines not yet seen (non-FMA, other BLAS/numpy builds) and stays ~1e4 below the smallest real change (1.1e-5).
pub const RTOL: f64 = 1e-9;
const SEED: u64 = 0x6a09e667f3bcc909;

/// Calibration: append the worst component deviation, in units of L2, to
/// $HFMODEM_FLOAT_CALIBRATION whether or not the comparison passes.
fn calibrate(actual: &[f64], reference: &[f64], l2: f64) {
    let Some(path) = std::env::var_os("HFMODEM_FLOAT_CALIBRATION") else {
        return;
    };
    let worst = actual
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
        / if l2 > 0.0 { l2 } else { 1.0 };
    let test = std::thread::current().name().unwrap_or("?").to_owned();
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("calibration log");
    writeln!(
        file,
        "{{\"test\": \"native::{test}\", \"worst\": {worst:e}}}"
    )
    .expect("calibration log");
}

/// 32 unnormalised ±1 projections from the low 32 bits of one SplitMix64 word
/// per sample, starting at SEED; plus exact length, L2 norm and absolute peak.
#[derive(Clone)]
pub struct Fingerprint {
    count: usize,
    state: u64,
    projections: [f64; 32],
    squares: f64,
    peak: f64,
}

impl Fingerprint {
    pub fn new() -> Self {
        Self {
            count: 0,
            state: SEED,
            projections: [0.0; 32],
            squares: 0.0,
            peak: 0.0,
        }
    }
    pub fn push(&mut self, value: f64) {
        assert!(value.is_finite(), "non-finite fingerprint sample");
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        for (k, projection) in self.projections.iter_mut().enumerate() {
            *projection += if (z >> k) & 1 == 0 { -value } else { value };
        }
        self.count += 1;
        self.squares += value * value;
        self.peak = self.peak.max(value.abs());
    }
    fn values(&self) -> Vec<f64> {
        self.projections
            .into_iter()
            .chain([self.squares.sqrt(), self.peak])
            .collect()
    }
    pub fn line(&self) -> String {
        format!(
            "{} {}",
            self.count,
            self.values()
                .iter()
                .map(|v| format!("{v:?}"))
                .collect::<Vec<_>>()
                .join(" ")
        )
    }
    #[allow(dead_code)]
    pub fn matches(&self, reference: &Self) -> bool {
        calibrate(&self.values(), &reference.values(), self.squares.sqrt());
        self.count == reference.count
            && self
                .values()
                .iter()
                .zip(reference.values())
                .all(|(a, b)| (a - b).abs() <= RTOL * self.squares.sqrt())
    }
    #[allow(dead_code)]
    pub fn check_lines(actual: &str, reference: &str) {
        let parse = |s: &str| -> (usize, Vec<f64>) {
            let mut words = s.split_whitespace();
            (
                words.next().unwrap().parse().unwrap(),
                words.map(|w| w.parse().unwrap()).collect(),
            )
        };
        let (an, a) = parse(actual);
        let (bn, b) = parse(reference);
        assert_eq!(an, bn, "float count");
        assert_eq!(a.len(), 34);
        assert_eq!(b.len(), 34);
        calibrate(&a, &b, a[32]);
        let tolerance = RTOL * a[32];
        for (k, (a, b)) in a.iter().zip(b).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance,
                "fingerprint component {k}: {a:?} vs {b:?}, tolerance {tolerance:?}"
            );
        }
    }
}
