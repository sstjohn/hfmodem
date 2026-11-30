// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
/// Fold each tone and pick into its `width`-wide row of `out`, `tones` major;
/// true when every result is finite. `weight` holds 10 rows of `width`, `nfft`
/// is `weight.len()`, and `shifts` and `tones` are residues modulo `nfft`.
#[allow(clippy::too_many_arguments)]
pub fn fold_grid(
    spectra: &[&[[f64; 2]]],
    picks: &[usize],
    shifts: &[usize],
    tones: &[usize],
    weight: &[[f64; 2]],
    out: &mut [[f64; 2]],
    width: usize,
    fused: bool,
) -> bool {
    if fused {
        fold::<true>(spectra, picks, shifts, tones, weight, out, width)
    } else {
        fold::<false>(spectra, picks, shifts, tones, weight, out, width)
    }
}

fn fold<const FUSED: bool>(
    spectra: &[&[[f64; 2]]],
    picks: &[usize],
    shifts: &[usize],
    tones: &[usize],
    weight: &[[f64; 2]],
    out: &mut [[f64; 2]],
    width: usize,
) -> bool {
    let nfft = weight.len();
    let mut finite = true;
    for (c, &tone) in tones.iter().enumerate() {
        for (i, (&pick, &shift)) in picks.iter().zip(shifts).enumerate() {
            let spectrum = spectra[pick];
            let row = &mut out[(c * picks.len() + i) * width..][..width];
            row.fill([0.0, 0.0]);
            let mut a = (shift + tone) % nfft;
            let b = (tone + nfft - shift) % nfft;
            let mut y = if b == 0 { 0 } else { nfft - b };
            for weights in weight.chunks_exact(width) {
                let mut j = 0;
                while j < width {
                    // Split at either wrap, so both input streams are contiguous
                    // and the product loop has no modulo or wrap branches.
                    let len = (width - j).min(nfft - a).min(y + 1);
                    let xs = &spectrum[a..a + len];
                    let ys = &spectrum[y + 1 - len..y + 1];
                    for (((acc, w), x), y) in row[j..j + len]
                        .iter_mut()
                        .zip(&weights[j..j + len])
                        .zip(xs)
                        .zip(ys.iter().rev())
                    {
                        let zr = x[0] + y[0];
                        let zi = x[1] + (-y[1]);
                        let [wr, wi] = *w;
                        let (pr, pi) = if FUSED {
                            (zr.mul_add(wr, -(zi * wi)), zr.mul_add(wi, zi * wr))
                        } else {
                            (zr * wr - zi * wi, zr * wi + zi * wr)
                        };
                        acc[0] += pr;
                        acc[1] += pi;
                    }
                    j += len;
                    a += len;
                    if a == nfft {
                        a = 0;
                    }
                    y = if len == y + 1 { nfft - 1 } else { y - len };
                }
            }
            // A finite row had only finite intermediates, so its bits are
            // NumPy's; NaN signs and overflow paths need not be.
            finite &= row.iter().all(|z| z[0].is_finite() && z[1].is_finite());
        }
    }
    finite
}

#[cfg(test)]
mod tests {
    use super::fold_grid;

    #[test]
    fn matches_naive_reference_with_wraps() {
        let width = 3;
        let nfft = 30;
        let spectra: Vec<Vec<[f64; 2]>> = (0..2)
            .map(|s| {
                (0..nfft)
                    .map(|i| {
                        let t = (i + s * nfft) as f64;
                        [(t * 0.7).sin(), (t * 0.3 + 0.2).cos()]
                    })
                    .collect()
            })
            .collect();
        let spectra: Vec<&[[f64; 2]]> = spectra.iter().map(Vec::as_slice).collect();
        let weight: Vec<[f64; 2]> = (0..nfft)
            .map(|i| [(i as f64 * 0.2).cos(), (i as f64 * 0.4).sin()])
            .collect();
        let picks = [1, 0, 1];
        let shifts = [0, 7, 29];
        let tones = [2, 16];
        let mut expected = vec![[0.0, 0.0]; tones.len() * picks.len() * width];
        for (c, &tone) in tones.iter().enumerate() {
            for (i, (&pick, &shift)) in picks.iter().zip(&shifts).enumerate() {
                for j in 0..width {
                    let acc = &mut expected[(c * picks.len() + i) * width + j];
                    for k in 0..10 {
                        let p = k * width + j;
                        let x = spectra[pick][(shift + tone + p) % nfft];
                        let y_index = (shift as isize - tone as isize - p as isize)
                            .rem_euclid(nfft as isize)
                            as usize;
                        let y = spectra[pick][y_index];
                        let z = [x[0] + y[0], x[1] - y[1]];
                        let w = weight[p];
                        acc[0] += w[0] * z[0] - w[1] * z[1];
                        acc[1] += w[0] * z[1] + w[1] * z[0];
                    }
                }
            }
        }
        for fused in [false, true] {
            let mut out = vec![[0.0, 0.0]; expected.len()];
            assert!(fold_grid(
                &spectra, &picks, &shifts, &tones, &weight, &mut out, width, fused,
            ));
            for (actual, expected) in out.iter().zip(&expected) {
                for component in 0..2 {
                    assert!((actual[component] - expected[component]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn nan_in_picked_spectrum_returns_false() {
        let mut spectrum = [[1.0, 0.5]; 30];
        spectrum[7][0] = f64::NAN;
        for fused in [false, true] {
            let mut out = [[0.0, 0.0]; 3];
            assert!(!fold_grid(
                &[&spectrum],
                &[0],
                &[0],
                &[2],
                &[[1.0, 0.0]; 30],
                &mut out,
                3,
                fused,
            ));
        }
    }
}
