// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

/// Soft Viterbi over a rate-1/2 trellis whose state holds the newest input in
/// bit 0. `branch[p * half + j]` holds, for both states `2j` and `2j + 1`, which
/// of the four signed sums joins them to predecessor `p * half + j`. Ties keep
/// predecessor 0 and a free end takes the first state of the best metric. The
/// sum of `|soft|` must be finite.
pub fn viterbi(soft: &[f64], branch: &[[u8; 2]], pinned: bool, bits: &mut [u8]) {
    // Fixed widths let the butterfly loop vectorise without bounds checks.
    match branch.len() {
        4 => run::<2>(soft, branch, pinned, bits),
        8 => run::<4>(soft, branch, pinned, bits),
        16 => run::<8>(soft, branch, pinned, bits),
        32 => run::<16>(soft, branch, pinned, bits),
        64 => run::<32>(soft, branch, pinned, bits),
        128 => run::<64>(soft, branch, pinned, bits),
        256 => run::<128>(soft, branch, pinned, bits),
        _ => unreachable!("trellis width is validated by the caller"),
    }
}

/// Trellis widths `viterbi` takes: constraint lengths 3 to 9.
pub fn supported(states: usize) -> bool {
    states.is_power_of_two() && (4..=256).contains(&states)
}

fn run<const HALF: usize>(soft: &[f64], branch: &[[u8; 2]], pinned: bool, bits: &mut [u8]) {
    // [2 * predecessor + newest bit][coded bit][butterfly]
    let mut signs = [[[0.; HALF]; 2]; 4];
    for (at, pair) in branch.iter().enumerate() {
        for (bit, &sum) in pair.iter().enumerate() {
            let k = 2 * (at / HALF) + bit;
            signs[k][0][at % HALF] = if sum & 2 == 0 { 1. } else { -1. };
            signs[k][1][at % HALF] = if sum & 1 == 0 { 1. } else { -1. };
        }
    }
    let floor = if pinned { -1e12 } else { 0. };
    let mut metric = [[floor; HALF]; 2];
    metric[0][0] = 0.;
    let mut decisions = vec![[[0u8; HALF]; 2]; bits.len()];
    for (r, decision) in soft.chunks_exact(2).zip(&mut decisions) {
        let mut next = [[0.; HALF]; 2];
        for bit in 0..2 {
            let (s0, s1) = (&signs[bit], &signs[2 + bit]);
            for j in 0..HALF {
                let c0 = metric[0][j] + (s0[0][j] * r[0] + s0[1][j] * r[1]);
                let c1 = metric[1][j] + (s1[0][j] * r[0] + s1[1][j] * r[1]);
                next[bit][j] = if c1 > c0 { c1 } else { c0 };
                decision[bit][j] = (c1 > c0) as u8;
            }
        }
        for j in 0..HALF {
            let state = 2 * j;
            metric[state / HALF][state % HALF] = next[0][j];
            metric[state / HALF][state % HALF + 1] = next[1][j];
        }
    }
    let mut state = 0;
    if !pinned {
        let mut best = metric[0][0];
        for (at, &m) in metric.as_flattened().iter().enumerate() {
            if m > best {
                (state, best) = (at, m);
            }
        }
    }
    for (bit, decision) in bits.iter_mut().zip(&decisions).rev() {
        *bit = (state & 1) as u8;
        let j = state >> 1;
        state = j + HALF * decision[state & 1][j] as usize;
    }
}
