// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

pub fn mix_correction(
    audio: &[f64],
    quadrature: &[f64],
    turn: &[[f64; 2]],
    blocks: &[[f64; 2]],
    out: &mut [f64],
) {
    for (((x, q), out), b) in audio
        .chunks(turn.len())
        .zip(quadrature.chunks(turn.len()))
        .zip(out.chunks_mut(turn.len()))
        .zip(blocks)
    {
        for (((&x, &q), out), t) in x.iter().zip(q).zip(out).zip(turn) {
            let re = b[0] * t[0] - b[1] * t[1];
            let im = b[0] * t[1] + b[1] * t[0];
            *out = x * re - q * im;
        }
    }
}

pub trait Sample: Copy {
    fn as_f64(self) -> f64;
}
impl Sample for f64 {
    fn as_f64(self) -> f64 {
        self
    }
}
impl Sample for f32 {
    fn as_f64(self) -> f64 {
        self as f64
    }
}

pub fn sampled<T: Sample>(
    audio: &[T],
    indices: &[i64],
    pulse: &[f64],
    carriers: &[[f64; 2]],
    period: usize,
    origin: i64,
    out: &mut [[f64; 2]],
) {
    let tones = carriers.len() / period;
    let m = pulse.len();
    // Two-tone interleaving matches pair_dot. Wider banks are tone-major so
    // each FIR reduction uses contiguous coefficients and register sums.
    let weights: Vec<_> = if tones == 2 {
        pulse
            .iter()
            .enumerate()
            .flat_map(|(a, &p)| {
                carriers[(a % period) * tones..(a % period + 1) * tones]
                    .iter()
                    .map(move |z| [p * z[0], p * z[1]])
            })
            .collect()
    } else {
        (0..tones)
            .flat_map(|tone| {
                pulse.iter().enumerate().map(move |(a, &p)| {
                    let z = carriers[(a % period) * tones + tone];
                    [p * z[0], p * z[1]]
                })
            })
            .collect()
    };
    for (&n, row) in indices.iter().zip(out.chunks_exact_mut(tones)) {
        row.fill([0., 0.]);
        let start = n - (m as i64 - 1);
        let lo = (-start).max(0) as usize;
        let hi = (audio.len() as i64 - start).clamp(0, m as i64) as usize;
        let history = &audio[(start + lo as i64) as usize..(start + hi as i64) as usize];
        if tones == 2 {
            row.copy_from_slice(&pair_dot(history, &weights[lo * tones..hi * tones]));
        } else {
            for (tone, z) in row.iter_mut().enumerate() {
                *z = tone_dot(history, &weights[tone * m + lo..tone * m + hi]);
            }
        }
        let phase = ((start.rem_euclid(period as i64) + origin.rem_euclid(period as i64))
            % period as i64) as usize;
        for (z, c) in row
            .iter_mut()
            .zip(&carriers[phase * tones..(phase + 1) * tones])
        {
            *z = [z[0] * c[0] - z[1] * c[1], z[0] * c[1] + z[1] * c[0]];
        }
    }
}

fn tone_dot<T: Sample>(history: &[T], weights: &[[f64; 2]]) -> [f64; 2] {
    let mut sums = [[0.; 2]; 4];
    let mut samples = history.chunks_exact(4);
    let mut taps = weights.chunks_exact(4);
    for (x, w) in samples.by_ref().zip(taps.by_ref()) {
        for lane in 0..4 {
            let x = x[lane].as_f64();
            sums[lane][0] += x * w[lane][0];
            sums[lane][1] += x * w[lane][1];
        }
    }
    let mut sum = [0.; 2];
    for lane in sums {
        sum[0] += lane[0];
        sum[1] += lane[1];
    }
    for (&x, w) in samples.remainder().iter().zip(taps.remainder()) {
        let x = x.as_f64();
        sum[0] += x * w[0];
        sum[1] += x * w[1];
    }
    sum
}

fn pair_dot<T: Sample>(history: &[T], weights: &[[f64; 2]]) -> [[f64; 2]; 2] {
    // The fixed SL1 shape and independent sums keep FIR accumulation in registers.
    let mut sums = [[0.; 4]; 4];
    let mut samples = history.chunks_exact(4);
    let mut taps = weights.chunks_exact(8);
    for (x, w) in samples.by_ref().zip(taps.by_ref()) {
        for lane in 0..4 {
            let x = x[lane].as_f64();
            sums[lane][0] += x * w[2 * lane][0];
            sums[lane][1] += x * w[2 * lane][1];
            sums[lane][2] += x * w[2 * lane + 1][0];
            sums[lane][3] += x * w[2 * lane + 1][1];
        }
    }
    let mut sum = [0.; 4];
    for lane in sums {
        for (s, x) in sum.iter_mut().zip(lane) {
            *s += x;
        }
    }
    for (&x, w) in samples
        .remainder()
        .iter()
        .zip(taps.remainder().chunks_exact(2))
    {
        let x = x.as_f64();
        sum[0] += x * w[0][0];
        sum[1] += x * w[0][1];
        sum[2] += x * w[1][0];
        sum[3] += x * w[1][1];
    }
    [[sum[0], sum[1]], [sum[2], sum[3]]]
}

fn norm(z: [f64; 2]) -> f64 {
    z[0].hypot(z[1])
}
fn angle(z: [f64; 2]) -> f64 {
    z[1].atan2(z[0])
}
fn correlate(d: &[[f64; 2]], templates: &[[f64; 2]], width: usize) -> ([f64; 2], usize, bool) {
    let mut best = [0., 0.];
    let mut best_mag = -1.;
    let mut runner = -1.;
    let mut index = 0;
    for (i, t) in templates.chunks_exact(width).enumerate() {
        let mut z = [0., 0.];
        for (a, b) in d.iter().zip(t) {
            z[0] += a[0] * b[0] + a[1] * b[1];
            z[1] += a[1] * b[0] - a[0] * b[1];
        }
        let mag = norm(z);
        if mag > best_mag {
            runner = best_mag;
            best_mag = mag;
            best = z;
            index = i;
        } else if mag > runner {
            runner = mag;
        }
    }
    (best, index, (best_mag - runner).abs() <= 1e-10)
}

#[allow(clippy::too_many_arguments)]
pub fn header_scores(
    values: &[[f64; 2]],
    units: usize,
    combs: &[u8],
    orders: &[i64],
    constants: &[[f64; 2]],
    variables: &[[f64; 2]],
    variable_only: bool,
    out: &mut [f64],
    discrete: &mut [i64],
    uncertain: &mut [u8],
) {
    let mut diffs = vec![[[0.; 2]; 8]; units];
    let mut corrs = vec![[0.; 2]; units];
    let mut ties = vec![false; units];
    for (p, samples) in values.chunks_exact(units * 9).enumerate() {
        let mut unsure = false;
        for (u, ((d, corr), y)) in diffs
            .iter_mut()
            .zip(&mut corrs)
            .zip(samples.chunks_exact(9))
            .enumerate()
        {
            for (a, pair) in d.iter_mut().zip(y.windows(2)) {
                let z = [
                    pair[1][0] * pair[0][0] + pair[1][1] * pair[0][1],
                    pair[1][1] * pair[0][0] - pair[1][0] * pair[0][1],
                ];
                unsure |= !z[0].is_finite() || !z[1].is_finite();
                let den = norm(z) + 1e-12;
                *a = [z[0] / den, z[1] / den];
            }
            if !variable_only && combs.chunks_exact(units).any(|c| c[u] != 0) {
                let (z, _, tie) = correlate(d, constants, 8);
                *corr = z;
                ties[u] = tie;
            }
        }
        let mut best = [0., 0.];
        let mut best_mag = 0.;
        let mut vh = 0;
        let mut swap = 0;
        let mut runner: f64 = -1.;
        let mut best_unsure = false;
        for (h, pair) in orders.chunks_exact(2).enumerate() {
            let mut v = [[0.; 2]; 16];
            for s in 0..8 {
                for c in 0..2 {
                    v[2 * s + c] = diffs[pair[c] as usize][s];
                }
            }
            let (z, i, tie) = correlate(&v, variables, 16);
            let mag = norm(z);
            if mag > best_mag {
                runner = best_mag;
                best_mag = mag;
                best = z;
                vh = i as i64;
                swap = i64::from(h >= orders.len() / 4);
                best_unsure = tie;
            } else {
                runner = runner.max(mag);
            }
        }
        unsure |= best_unsure || (best_mag - runner).abs() <= 1e-10;
        let (mut fit, mut rot) = if variable_only {
            (best_mag / 16., angle(best))
        } else {
            (0., 0.)
        };
        if !variable_only {
            let mut first = true;
            let mut next_fit: f64 = -1.;
            for comb in combs.chunks_exact(units) {
                let mut sum = 0.;
                let mut unit = [0., 0.];
                let mut count = 0;
                for (u, &take) in comb.iter().enumerate() {
                    if take == 0 {
                        continue;
                    }
                    let mag = norm(corrs[u]);
                    sum += mag;
                    unit[0] += corrs[u][0] / (mag + 1e-12);
                    unit[1] += corrs[u][1] / (mag + 1e-12);
                    count += 1;
                    unsure |= ties[u];
                }
                let score = if count == 0 {
                    0.
                } else {
                    sum / (8 * count) as f64
                };
                let rotation = if count == 0 { 0. } else { angle(unit) };
                if first || score > fit {
                    next_fit = fit;
                    fit = score;
                    rot = rotation;
                    first = false;
                } else {
                    next_fit = next_fit.max(score);
                }
            }
            // Identical combs are a semantic tie; the Python side resolves its own ordering.
            unsure |= combs.len() / units > 1 && (fit - next_fit).abs() <= 1e-10;
        }
        out[2 * p] = fit;
        out[2 * p + 1] = rot;
        discrete[2 * p] = vh;
        discrete[2 * p + 1] = swap;
        uncertain[p] = u8::from(unsure || !fit.is_finite() || !rot.is_finite());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_padding_and_origin() {
        let audio = [1., 2.];
        let mut out = [[0.; 2]; 4];
        sampled(
            &audio,
            &[0, 1, 2, 3],
            &[3., 2., 1.],
            &[[1., 0.]],
            1,
            71,
            &mut out,
        );
        assert_eq!(out, [[1., 0.], [4., 0.], [7., 0.], [6., 0.]]);
    }

    #[test]
    fn pair_dot_keeps_remainder() {
        let weights: Vec<_> = (0..5).flat_map(|_| [[1., 2.], [3., 4.]]).collect();
        assert_eq!(
            pair_dot(&[1., 2., 3., 4., 5.], &weights),
            [[15., 30.], [45., 60.]]
        );
    }

    #[test]
    fn first_template_wins_a_tie() {
        let (z, i, tie) = correlate(&[[1., 0.]; 8], &[[1., 0.]; 128], 8);
        assert_eq!((z, i, tie), ([8., 0.], 0, true));
    }

    #[test]
    fn zero_scores_keep_first_discrete_result() {
        let mut out = [f64::NAN; 2];
        let mut discrete = [-1; 2];
        let mut uncertain = [0];
        header_scores(
            &[[0.; 2]; 18],
            2,
            &[],
            &[0, 1, 1, 0],
            &[[1., 0.]; 128],
            &[[1., 0.]; 256],
            true,
            &mut out,
            &mut discrete,
            &mut uncertain,
        );
        assert_eq!(out, [0., 0.]);
        assert_eq!(discrete, [0, 0]);
        assert_eq!(uncertain, [1]);
    }
}
