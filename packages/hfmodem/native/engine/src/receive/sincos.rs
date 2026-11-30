// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

//! The sine and cosine of one angle, as the platform's sincos computes them.
//!
//! N's validated arithmetic is its optimised build, where LLVM fuses a sin and
//! a cos of one value into the platform's sincos: Darwin's `__sincos_stret`,
//! whose last bits differ from separate `sin` and `cos`, and glibc's `sincos`,
//! whose do not. Calling them by name keeps those bits whatever the optimiser,
//! the profile or the shape of the caller.

#![allow(unsafe_code)]
// A libm entry point is foreign; declaring it takes an `unsafe extern` block.

#[cfg(target_vendor = "apple")]
pub fn sin_cos(x: f64) -> (f64, f64) {
    #[repr(C)]
    struct SinCos {
        sin: f64,
        cos: f64,
    }
    unsafe extern "C" {
        // SAFETY: a pure function of one double, returning both results by
        // value in registers, as the C struct `{ double sin, cos; }`.
        safe fn __sincos_stret(x: f64) -> SinCos;
    }
    let r = __sincos_stret(x);
    (r.sin, r.cos)
}

#[cfg(target_os = "linux")]
pub fn sin_cos(x: f64) -> (f64, f64) {
    unsafe extern "C" {
        fn sincos(x: f64, sin: *mut f64, cos: *mut f64);
    }
    let (mut sin, mut cos) = (0.0, 0.0);
    // SAFETY: sincos writes one double through each pointer, both to live locals.
    unsafe { sincos(x, &mut sin, &mut cos) };
    (sin, cos)
}

/// With no platform sincos, LLVM keeps the two calls separate, as here.
#[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
pub fn sin_cos(x: f64) -> (f64, f64) {
    (x.sin(), x.cos())
}

#[cfg(test)]
#[path = "../../test-support/fingerprint.rs"]
mod fingerprint;
#[cfg(test)]
#[path = "../../test-support/sincos_reference.rs"]
mod reference;

#[cfg(test)]
mod tests {
    use super::fingerprint::Fingerprint;
    use super::reference::angles;
    use super::sin_cos;
    use rustfft::{Fft, FftDirection, algorithm::Dft, num_complex::Complex64};

    #[test]
    fn every_profile_gives_the_release_bits() {
        let mut actual = Fingerprint::new();
        for (sin, cos) in angles().map(sin_cos) {
            actual.push(sin);
            actual.push(cos);
        }
        Fingerprint::check_lines(
            &actual.line(),
            include_str!("../../test-support/sincos_reference.txt"),
        );
    }

    #[test]
    fn sincos_fingerprint_rejects_a_changed_sample_block() {
        let mut reference = Fingerprint::new();
        let mut changed = Fingerprint::new();
        for (i, (sin, cos)) in angles().map(sin_cos).enumerate() {
            reference.push(sin);
            reference.push(cos);
            let gain = if (48_000..48_048).contains(&i) {
                1.001
            } else {
                1.0
            };
            changed.push(gain * sin);
            changed.push(gain * cos);
        }
        assert!(!changed.matches(&reference));
    }

    /// RustFFT's twiddles are its own cos and sin, inlined into this crate, so
    /// they take the platform sincos only when this crate is optimised: the
    /// dev profile's opt-level keeps them on it.
    #[test]
    fn rustfft_twiddles_take_the_platform_sincos() {
        for n in [960, 1024, 1920, 2048] {
            let mut x = vec![Complex64::default(); n];
            x[1].re = 1.0;
            Dft::new(n, FftDirection::Forward).process(&mut x);
            // The sum's +0 stands for sin(-0) at k = 0.
            for (k, w) in x.iter().enumerate().skip(1) {
                let (sin, cos) = sin_cos(-2.0 * std::f64::consts::PI / n as f64 * k as f64);
                let tolerance = super::fingerprint::RTOL * (cos * cos + sin * sin).sqrt();
                assert!(
                    (w.re - cos).abs() <= tolerance && (w.im - sin).abs() <= tolerance,
                    "{n}/{k}"
                );
            }
        }
    }
}
