// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use super::spectral::FftCache;
use super::work::{Lease, lease};
use rustfft::num_complex::Complex64 as C;
use std::f64::consts::{PI, TAU};

pub const ARM: f64 = 0.94;
pub type Marker = (f64, usize, usize, i32, f64, bool);
const POINTS: [u32; 32] = [
    0, 16, 8, 4, 2, 30, 18, 1, 21, 5, 7, 26, 3, 29, 31, 12, 20, 25, 23, 6, 27, 11, 17, 14, 13, 9,
    10, 15, 19, 22, 28, 24,
];
const WORDS: [(u32, u32); 16] = [
    (8, 1),
    (2, 0),
    (9, 1),
    (11, 1),
    (18, 0),
    (16, 1),
    (27, 0),
    (25, 0),
    (28, 1),
    (30, 0),
    (21, 1),
    (23, 1),
    (14, 1),
    (12, 0),
    (7, 1),
    (5, 1),
];

pub fn codewords() -> [[[C; 8]; 16]; 2] {
    std::array::from_fn(|lane| {
        std::array::from_fn(|k| {
            std::array::from_fn(|t| {
                let (a, sign) = WORDS[k];
                let chip = |i: usize| {
                    if ((a & POINTS[i]).count_ones() + sign) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                };
                C::new(chip(lane * 16 + 2 * t), chip(lane * 16 + 2 * t + 1))
            })
        })
    })
}

pub fn bin_phasors(audio: &[f32]) -> Lease<[C; 32]> {
    super::work::complete(bin_phasors_work(audio))
}

pub async fn bin_phasors_work(audio: &[f32]) -> Lease<[C; 32]> {
    let mut bb = lease(audio.len().div_ceil(5));
    for (i, &x) in audio.iter().step_by(5).enumerate() {
        bb.push(C::from_polar(x as f64, -TAU * 1500.0 * i as f64 / 9600.0));
        if i % 128 == 127 {
            super::work::checkpoint().await;
        }
    }
    let mut dec = lease(bb.len() / 12);
    for i in (11..bb.len()).step_by(12) {
        let mut z = C::new(0.0, 0.0);
        for j in 0..96.min(i + 1) {
            z += bb[i - j] * LOWPASS[j];
        }
        dec.push(z);
        if dec.len() % 16 == 0 {
            super::work::checkpoint().await;
        }
    }
    if dec.len() < 32 {
        return Lease::default();
    }
    let mut fft = FftCache;
    let mut out = lease(dec.len() - 31);
    for w in dec.windows(32) {
        let mut z = std::array::from_fn(|i| w[31 - i] * WINDOW[i]);
        fft.transform(&mut z, true);
        out.push(z.map(|v| v / 32.0));
        if out.len() % 4 == 0 {
            super::work::checkpoint().await;
        }
    }
    out
}

pub fn bin_differentials(audio: &[f32]) -> Lease<[f64; 32]> {
    super::work::complete(bin_differentials_work(audio))
}

pub async fn bin_differentials_work(audio: &[f32]) -> Lease<[f64; 32]> {
    let z = bin_phasors_work(audio).await;
    if z.len() < 9 {
        return Lease::default();
    }
    let mut out = lease(z.len() - 8);
    for i in 8..z.len() {
        out.push(std::array::from_fn(|b| {
            (z[i][b].arg() - z[i - 8][b].arg() + PI).rem_euclid(TAU) - PI
        }));
        if i % 4 == 0 {
            super::work::checkpoint().await;
        }
    }
    out
}

pub fn carrier_bins(b: usize) -> (usize, usize) {
    ((b + 16) % 32, (b + 24) % 32)
}

pub fn lane_tones(b: usize, swapped: bool) -> (usize, usize) {
    let (lo, hi) = carrier_bins(b);
    if swapped { (lo, hi) } else { (hi, lo) }
}

pub fn find_markers(audio: &[f32], threshold: f64) -> Lease<Marker> {
    super::work::complete(find_markers_work(audio, threshold)).unwrap()
}

pub async fn find_markers_work(
    audio: &[f32],
    threshold: f64,
) -> Result<Lease<Marker>, &'static str> {
    let differentials = bin_differentials_work(audio).await;
    let mut u = lease(differentials.len());
    for chunk in differentials.chunks(16) {
        u.extend(chunk.iter().map(|d| d.map(|x| C::from_polar(1.0, x))));
        super::work::checkpoint().await;
    }
    let codes = codewords();
    let mut hits = Lease::default();
    let ceiling = 16.0 * 2.0f64.sqrt();
    for b in 0..24 {
        for swapped in [false, true] {
            let (late, lead) = lane_tones(b, swapped);
            let mut by_sense: [Lease<Marker>; 2] = Default::default();
            for i in 60..u.len() {
                super::work::checkpoint().await;
                for k in 0..16 {
                    let mut a = [C::new(0.0, 0.0); 2];
                    let mut c = [C::new(0.0, 0.0); 2];
                    for t in 0..8 {
                        let x = u[i - 4 - 8 * t][lead];
                        let y = u[i - 8 * t][late];
                        a[0] += x * codes[0][k][t];
                        c[0] += y * codes[1][k][t];
                        a[1] += x.conj() * codes[0][k][t];
                        c[1] += y.conj() * codes[1][k][t];
                    }
                    for (j, sense) in [(0, 1), (1, -1)] {
                        let score = (a[j] + c[j]).norm() / ceiling;
                        if score > threshold {
                            super::p1_live_memory::trace_limit(
                                hits.len() + by_sense.iter().map(|s| s.len()).sum::<usize>() + 1,
                                4096,
                            )?;
                            super::work::push(
                                &mut by_sense[j],
                                ((i + 8) as f64 / 800.0, b, k, sense, score, swapped),
                            )
                            .await;
                        }
                    }
                }
            }
            // Equal-score hits retain the reference's sense-major precedence.
            for sense in &mut by_sense {
                for hit in sense.drain(..) {
                    super::work::push(&mut hits, hit).await;
                }
            }
        }
    }
    super::work::sort(&mut hits, |a, b| b.4.total_cmp(&a.4)).await;
    let mut kept: Lease<Marker> = lease(hits.len());
    for h in hits.drain(..) {
        let mut separate = true;
        for chunk in kept.chunks(128) {
            if chunk.iter().any(|g| (h.0 - g.0).abs() <= 0.04) {
                separate = false;
                break;
            }
            super::work::checkpoint().await;
        }
        if separate {
            kept.push(h);
        }
        super::work::checkpoint().await;
    }
    super::work::sort(&mut kept, |a, b| a.partial_cmp(b).unwrap()).await;
    Ok(kept)
}

pub fn veto(markers: &[Marker], start: f64, end: f64) -> bool {
    markers
        .iter()
        .any(|m| m.4 >= ARM && m.0 < end && m.0 + if m.2 & 8 == 0 { 0.72 } else { 3.2 } > start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_fft_is_reused_across_calls() {
        std::thread::spawn(|| {
            let audio: Vec<_> = (0..4800).map(|i| (i as f32 * 0.19).sin()).collect();
            let first = bin_phasors(&audio);
            assert_eq!(FftCache.planned_sizes(), 1);
            assert_eq!(FftCache.scratch_bytes()[0].0, 32);
            let hits = FftCache.cache_hits();
            let second = bin_phasors(&audio);
            assert_eq!(FftCache.planned_sizes(), 1);
            assert_eq!(FftCache.cache_hits() - hits, second.len());
            for (a, b) in first.iter().flatten().zip(second.iter().flatten()) {
                assert_eq!(
                    (a.re.to_bits(), a.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits())
                );
            }
        })
        .join()
        .unwrap();
    }
}

#[rustfmt::skip]
const WINDOW: [f64; 32] = [
    0.002707585703757375, 0.004512873070602108, 0.0038183900950424497, -2.0149337982342773e-18,
    -0.00580196936519438, -0.010530037164738253, -0.009927814247110377, 3.6268808368216985e-18,
    0.02127388767237939, 0.05265018582369126, 0.08935032822399341, 0.12405407774538446,
    0.1489172137066557, 0.15795055747107378, 0.1489172137066557, 0.12405407774538446,
    0.08935032822399341, 0.05265018582369126, 0.02127388767237939, 3.6268808368216985e-18,
    -0.009927814247110377, -0.010530037164738253, -0.00580196936519438, -2.0149337982342773e-18,
    0.0038183900950424497, 0.004512873070602108, 0.002707585703757375, 0.0,
    0.0, 0.0, 0.0, 0.0,
];

#[rustfmt::skip]
const LOWPASS: [f64; 96] = [
    -8.227340207352181e-06, -3.673591844915388e-05, -8.330782007122223e-05, -0.00014809506623678296,
    -0.00022784675028208136, -0.00031521669713042484, -0.00039850386169778407, -0.0004619791843159633,
    -0.00048690430069088064, -0.0004532747479659078, -0.00034222856621897826, -0.00013895930560870145,
    0.00016412803865474524, 0.0005643655937798252, 0.0010462812718147745, 0.0015799917777087173,
    0.0021209248593282697, 0.0026111844843588693, 0.002982741428713706, 0.003162458618886886,
    0.003078759481397367, 0.002669537490018713, 0.001890708360115263, 0.0007246463194800961,
    -0.0008123554631829716, -0.0026644850145841215, -0.0047334938406295895, -0.006879128803211197,
    -0.008923342279955036, -0.010658401856486959, -0.01185866923705764, -0.012295453616854244,
    -0.011754002553263742, -0.010051408967488037, -0.007054018623543326, -0.002692843778039481,
    0.00302445868339181, 0.010006298802737242, 0.018075496048236248, 0.026973777869148435,
    0.03637247343548893, 0.045888927484433885, 0.05510766285201124, 0.06360488792336613,
    0.07097461851390714, 0.0768544954893748, 0.08094935045406419, 0.0830507083127543,
    0.0830507083127543, 0.08094935045406419, 0.0768544954893748, 0.07097461851390714,
    0.06360488792336613, 0.05510766285201124, 0.045888927484433885, 0.03637247343548893,
    0.026973777869148435, 0.018075496048236248, 0.010006298802737242, 0.00302445868339181,
    -0.002692843778039481, -0.007054018623543326, -0.010051408967488037, -0.011754002553263742,
    -0.012295453616854244, -0.01185866923705764, -0.010658401856486959, -0.008923342279955036,
    -0.006879128803211197, -0.0047334938406295895, -0.0026644850145841215, -0.0008123554631829716,
    0.0007246463194800961, 0.001890708360115263, 0.002669537490018713, 0.003078759481397367,
    0.003162458618886886, 0.002982741428713706, 0.0026111844843588693, 0.0021209248593282697,
    0.0015799917777087173, 0.0010462812718147745, 0.0005643655937798252, 0.00016412803865474524,
    -0.00013895930560870145, -0.00034222856621897826, -0.0004532747479659078, -0.00048690430069088064,
    -0.0004619791843159633, -0.00039850386169778407, -0.00031521669713042484, -0.00022784675028208136,
    -0.00014809506623678296, -8.330782007122223e-05, -3.673591844915388e-05, -8.227340207352181e-06,
];
