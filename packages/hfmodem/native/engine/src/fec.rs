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

const DEAD: f64 = -1e9;
const WINDOW: usize = 128;
const WARM: usize = 32;

/// `[state][input] -> (next state, parity)` of the (13,15) octal recursive code.
const fn rsc() -> [[(usize, f64); 2]; 8] {
    let mut out = [[(0, 0.); 2]; 8];
    let mut s = 0;
    while s < 8 {
        let mut u = 0;
        while u < 2 {
            let (r0, r1, r2) = (s & 1, (s >> 1) & 1, (s >> 2) & 1);
            let a = (u ^ r1 ^ r2) & 1;
            out[s][u] = (a | (r0 << 1) | (r1 << 2), if (a ^ r0 ^ r2) & 1 == 0 { 1. } else { -1. });
            u += 1;
        }
        s += 1;
    }
    out
}

/// `[state] -> [(predecessor, input); 2]`, predecessors in ascending order.
const fn entering(next: &[[(usize, f64); 2]; 8]) -> [[(usize, usize); 2]; 8] {
    let mut out = [[(0, 0); 2]; 8];
    let mut filled = [0; 8];
    let mut s = 0;
    while s < 8 {
        let mut u = 0;
        while u < 2 {
            let d = next[s][u].0;
            out[d][filled[d]] = (s, u);
            filled[d] += 1;
            u += 1;
        }
        s += 1;
    }
    out
}

const RSC: [[(usize, f64); 2]; 8] = rsc();
const ENTERING: [[(usize, usize); 2]; 8] = entering(&RSC);

fn max_star(x: f64, y: f64) -> f64 {
    if x == y {
        return x + std::f64::consts::LN_2;
    }
    let t = x - y;
    if t > 0. {
        x + (-t).exp().ln_1p()
    } else if t <= 0. {
        y + t.exp().ln_1p()
    } else {
        t
    }
}

fn normalise(metric: &mut [f64; 8]) {
    let top = metric.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if top > DEAD / 2. {
        metric.iter_mut().for_each(|m| *m -= top);
    }
}

/// Extrinsic log-MAP values of the information bits of one terminated (13,15)
/// constituent. `half[t]` is half the systematic plus a-priori value of step
/// `t` and `parity[t]` half its parity value, the three tail steps included;
/// positive means zero. The trellis is cut into windows of 128 steps, each
/// entered from a uniform metric 32 steps early.
pub fn log_map(half: &[f64], parity: &[f64], extrinsic: &mut [f64]) {
    let steps = half.len();
    let window = WINDOW.min(steps);
    let warm = WARM.min(window);
    let windows = steps.div_ceil(window);
    let gamma = |t: usize, s: usize, u: usize| {
        if t < steps {
            half[t] * if u == 0 { 1. } else { -1. } + parity[t] * RSC[s][u].1
        } else {
            0.
        }
    };
    let pinned = {
        let mut m = [DEAD; 8];
        m[0] = 0.;
        m
    };
    let mut alpha = vec![[0.; 8]; windows * window];
    let mut beta = vec![[0.; 8]; windows * window];
    for w in 0..windows {
        let mut a = [0.; 8];
        for k in 0..window + warm {
            if k == warm && w == 0 {
                a = pinned;
            }
            if k >= warm {
                alpha[w * window + k - warm] = a;
                if k == window + warm - 1 {
                    break;
                }
            }
            // Steps ahead of the trellis carry no metric.
            let t = (w * window + k).wrapping_sub(warm);
            let mut next = [0.; 8];
            for (d, into) in ENTERING.iter().enumerate() {
                let [(s0, u0), (s1, u1)] = *into;
                let (live0, live1) = (a[s0] > DEAD / 2., a[s1] > DEAD / 2.);
                next[d] = if live0 || live1 {
                    max_star(
                        if live0 { a[s0] + gamma(t, s0, u0) } else { DEAD },
                        if live1 { a[s1] + gamma(t, s1, u1) } else { DEAD },
                    )
                } else {
                    DEAD
                };
            }
            normalise(&mut next);
            a = next;
        }
        let mut b = [0.; 8];
        for k in 0..window + warm {
            if (w + 1) * window + warm == steps + k {
                b = pinned;
            }
            if k >= warm {
                beta[w * window + window - 1 - (k - warm)] = b;
                if k == window + warm - 1 {
                    break;
                }
            }
            let t = w * window + window + warm - 1 - k;
            let mut next = [0.; 8];
            for (s, out) in RSC.iter().enumerate() {
                next[s] = max_star(
                    (b[out[0].0] + gamma(t, s, 0)).max(DEAD),
                    b[out[1].0] + gamma(t, s, 1),
                );
            }
            normalise(&mut next);
            b = next;
        }
    }
    for (t, e) in extrinsic.iter_mut().enumerate() {
        let mut l = [DEAD; 2];
        for (s, out) in RSC.iter().enumerate() {
            for (u, l) in l.iter_mut().enumerate() {
                *l = max_star(*l, (alpha[t][s] + parity[t] * out[u].1) + beta[t][out[u].0]);
            }
        }
        *e = l[0] - l[1];
    }
}
