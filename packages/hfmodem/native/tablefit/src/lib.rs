// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
// ABI 3: every buffer is caller-owned, aligned, contiguous and disjoint, and no
// borrowed pointer survives the call. Entries return a count, or -1 for an ABI
// or request-size mismatch, -2 for an invalid request, -3 for a caught panic,
// -4 when checks exceed the caller's capacity, -5 when one partition of the
// check search exceeds the caller's memory bound.
use std::{
    mem::size_of,
    panic::{AssertUnwindSafe, catch_unwind},
    slice,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    thread,
};

const ABI: u32 = 3;
const MAX_THREADS: u32 = 256;
const MISMATCH: i64 = -1;
const INVALID: i64 = -2;
const PANIC: i64 = -3;
const CAPACITY: i64 = -4;
const MEMORY: i64 = -5;

fn guarded(abi: u32, bytes: usize, expected: usize, body: impl FnOnce() -> i64) -> i64 {
    if abi != ABI || bytes != expected {
        return MISMATCH;
    }
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(PANIC)
}

// ---------------------------------------------------------------------------
// Generator battery. Every generator below is built from its published
// definition: the LCG multiplier/increment/modulus rows, MT19937 (Matsumoto and
// Nishimura 1998, with init_genrand and init_by_array), Knuth's subtractive
// generator as seeded by the .NET Random class, SplitMix64, PCG32 (O'Neill) and
// xoshiro256** (Blackman and Vigna).

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Observation {
    positions: [u32; 3],
    weights: [i32; 3],
    residue: u32,
    modulus: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Hit {
    state: u64,
    errors: u32,
    sign: i32,
    xor: u32,
    cos: i64,
    sin: i64,
}

#[repr(C)]
pub struct ScanRequest {
    family: u32,
    mapping: u32,
    stride: u32,
    direction: i32,
    xor: u32,
    draw_n: u32,
    threshold: u32,
    threads: u32,
    lo: u64,
    hi: u64,
    observations: *const Observation,
    count: usize,
    hits: *mut Hit,
    capacity: usize,
    values: *mut u32,
    length: usize,
    signs: u32,
    // With xor_count > 0 every listed XOR is scored in one pass and `xor` is unused.
    xors: *const u32,
    xor_count: usize,
    // With `deltas` set the request scores the resultant of each observation's
    // quantised increment less the generator's (see `Soft`), not residues.
    deltas: *const u32,
    cos: *const i32,
    sin: *const i32,
    period: u32,
    rho_num: u32,
    rho_den: u32,
}

/// Resultant mode. Observation i carries one increment, `deltas[i]` in units of
/// 1/8 lattice unit modulo `period` = 8m. Under sign s and XOR x, the term is
/// table[(deltas[i] - 8 s pi_i) mod period], pi_i the weighted draws; a lane
/// survives when (C^2 + S^2) den^2 >= num^2 n^2 A^2 with A = cos[0], i.e.
/// R >= (num/den) n, decided in exact integers.
struct Soft<'a> {
    deltas: &'a [u32],
    cos: &'a [i32],
    sin: &'a [i32],
    mask: i64,
    num: i64,
    den: i64,
}

#[derive(Clone, Copy)]
struct Lcg {
    a: u64,
    c: u64,
    m: u64,
    shift: u32,
}

fn lcg(family: u32) -> Option<Lcg> {
    let (a, c, m, shift) = match family {
        0 => (0x43fd43fd, 0xc39ec3, 1 << 24, 0),
        1 => (214013, 2531011, 1 << 31, 16),
        2 => (1103515245, 12345, 1 << 31, 16),
        3 => (16807, 0, (1 << 31) - 1, 0),
        4 => (48271, 0, (1 << 31) - 1, 0),
        5 => (22695477, 1, 1 << 32, 0),
        6 => (1664525, 1013904223, 1 << 32, 0),
        7 => (134775813, 1, 1 << 32, 0),
        8 => (0x43fd43fd, 0xc39ec3, 1 << 32, 0),
        _ => return None,
    };
    Some(Lcg { a, c, m, shift })
}

fn inverse(a: u64, m: u64) -> u64 {
    let (mut r, mut s, mut x, mut y) = (m as i64, a as i64, 0i64, 1i64);
    while s != 0 {
        let q = r / s;
        (r, s) = (s, r - q * s);
        (x, y) = (y, x - q * y);
    }
    x.rem_euclid(m as i64) as u64
}

fn affine(l: Lcg, steps: i64) -> (u64, u64) {
    let (mut a, mut c) = (l.a % l.m, l.c);
    if steps < 0 {
        a = inverse(a, l.m);
        c = (l.m - (a * c) % l.m) % l.m;
    }
    let (mut n, mut x, mut y) = (steps.unsigned_abs(), 1, 0);
    while n > 0 {
        if n & 1 != 0 {
            x = a * x % l.m;
            y = (a * y + c) % l.m;
        }
        c = (a * c + c) % l.m;
        a = a * a % l.m;
        n >>= 1;
    }
    (x, y)
}

fn mapped(raw: u64, range: u64, mapping: u32, n: u32) -> u32 {
    let u = raw as f64 / range as f64;
    match mapping {
        0 => ((raw as f32 / range as f32) * n as f32) as u32,
        1 | 12 | 13 => (u * n as f64) as u32,
        2 => (u * (n - 1) as f64) as u32,
        3 => (u * n as f64 + 0.5).floor() as u32,
        4 => (u * n as f64).round_ties_even() as u32,
        5 => ((u * (n + 1) as f64) as u32) % n,
        6 => ((u * n as f64) as u32 & 127).reverse_bits() >> 25,
        7 => (raw % n as u64) as u32,
        14 => ((raw as u128 * n as u128) / range as u128) as u32,
        _ => unreachable!(),
    }
}

struct Mt {
    words: [u32; 624],
    index: usize,
}

impl Mt {
    fn new(seed: u32, array: bool) -> Self {
        let mut t = Self {
            words: [0; 624],
            index: 624,
        };
        t.words[0] = if array { 19650218 } else { seed };
        for i in 1..624 {
            t.words[i] = 1812433253u32
                .wrapping_mul(t.words[i - 1] ^ (t.words[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        if array {
            let mut i = 1;
            for _ in 0..624 {
                t.words[i] = (t.words[i]
                    ^ (t.words[i - 1] ^ (t.words[i - 1] >> 30)).wrapping_mul(1664525))
                .wrapping_add(seed);
                i += 1;
                if i == 624 {
                    t.words[0] = t.words[623];
                    i = 1;
                }
            }
            for _ in 0..623 {
                t.words[i] = (t.words[i]
                    ^ (t.words[i - 1] ^ (t.words[i - 1] >> 30)).wrapping_mul(1566083941))
                .wrapping_sub(i as u32);
                i += 1;
                if i == 624 {
                    t.words[0] = t.words[623];
                    i = 1;
                }
            }
            t.words[0] = 0x80000000;
        }
        t
    }

    fn next(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let y = (self.words[i] & 0x80000000) | (self.words[(i + 1) % 624] & 0x7fffffff);
                self.words[i] = self.words[(i + 397) % 624]
                    ^ (y >> 1)
                    ^ if y & 1 == 0 { 0 } else { 0x9908b0df };
            }
            self.index = 0;
        }
        let mut y = self.words[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^ (y >> 18)
    }

    fn draw(&mut self, mapping: u32, n: u32) -> u32 {
        match mapping {
            8 => {
                let a = self.next() >> 5;
                let b = self.next() >> 6;
                (((a as u64 * (1 << 26) + b as u64) as f64 / (1u64 << 53) as f64) * n as f64) as u32
            }
            9 | 10 => rejection_draw(|| self.next(), mapping, n),
            _ => mapped(self.next() as u64, 1u64 << 32, mapping, n),
        }
    }
}

/// A rejection draw accepts each try with probability at least one half, so a
/// working generator fails REJECTION_TRIES tries in a row with probability at
/// most 2^-64. A state that does is degenerate: its draw is REJECTED, which no
/// observation can match, never a guessed value.
const REJECTION_TRIES: u32 = 64;
const REJECTED: u32 = u32::MAX;

fn rejection_draw(mut next: impl FnMut() -> u32, mapping: u32, n: u32) -> u32 {
    let bits = 32 - if mapping == 9 { n } else { n - 1 }.leading_zeros();
    for _ in 0..REJECTION_TRIES {
        let raw = next();
        let v = if mapping == 9 {
            raw >> (32 - bits)
        } else {
            raw & ((1u32 << bits) - 1)
        };
        if v < n {
            return v;
        }
    }
    REJECTED
}

struct Subtractive {
    words: [i32; 56],
    i: usize,
    j: usize,
}

impl Subtractive {
    fn new(seed: u32) -> Self {
        let seed = seed as i32;
        let sub = if seed == i32::MIN {
            i32::MAX
        } else {
            seed.abs()
        };
        let mut t = Self {
            words: [0; 56],
            i: 0,
            j: 21,
        };
        let mut mj = 161803398i32.wrapping_sub(sub);
        t.words[55] = mj;
        let mut mk = 1;
        for i in 1..55 {
            let ii = 21 * i % 55;
            t.words[ii] = mk;
            mk = mj.wrapping_sub(mk);
            if mk < 0 {
                mk += 2147483647;
            }
            mj = t.words[ii];
        }
        for _ in 0..4 {
            for i in 1..56 {
                t.words[i] = t.words[i].wrapping_sub(t.words[1 + (i + 30) % 55]);
                if t.words[i] < 0 {
                    t.words[i] += 2147483647;
                }
            }
        }
        t
    }

    fn next(&mut self) -> u64 {
        self.i = self.i % 55 + 1;
        self.j = self.j % 55 + 1;
        let mut v = self.words[self.i].wrapping_sub(self.words[self.j]);
        if v == 2147483647 {
            v -= 1;
        }
        if v < 0 {
            v += 2147483647;
        }
        self.words[self.i] = v;
        v as u64
    }
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

struct Small {
    family: u32,
    state: [u64; 4],
}

impl Small {
    fn new(family: u32, seed: u64) -> Self {
        let mut t = Self {
            family,
            state: [seed, 0, 0, 0],
        };
        if family == 14 {
            // PCG32's reference initstate with the fixed default initseq 54.
            t.state[0] = 0;
            t.next();
            t.state[0] = t.state[0].wrapping_add(seed);
            t.next();
        } else if family == 15 {
            let mut s = seed;
            for v in &mut t.state {
                *v = splitmix(&mut s);
            }
        }
        t
    }

    fn next(&mut self) -> u64 {
        match self.family {
            13 => splitmix(&mut self.state[0]),
            14 => {
                let old = self.state[0];
                self.state[0] = old.wrapping_mul(6364136223846793005).wrapping_add(109);
                (((old >> 18 ^ old) >> 27) as u32).rotate_right((old >> 59) as u32) as u64
            }
            15 => {
                let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
                let t = self.state[1] << 17;
                self.state[2] ^= self.state[0];
                self.state[3] ^= self.state[1];
                self.state[1] ^= self.state[2];
                self.state[0] ^= self.state[3];
                self.state[2] ^= t;
                self.state[3] = self.state[3].rotate_left(45);
                result
            }
            _ => unreachable!(),
        }
    }

    fn draw(&mut self, mapping: u32, n: u32) -> u32 {
        let raw = self.next();
        if self.family == 14 {
            return mapped(raw, 1 << 32, mapping, n);
        }
        if mapping == 14 {
            return ((raw as u128 * n as u128) >> 64) as u32;
        }
        if mapping == 7 {
            return (raw % n as u64) as u32;
        }
        mapped(raw >> 11, 1 << 53, mapping, n)
    }
}

enum Generator {
    Mt(Box<Mt>),
    Subtractive(Subtractive),
    Small(Small),
}

impl Generator {
    fn new(family: u32, seed: u64) -> Self {
        match family {
            10 | 11 => Self::Mt(Box::new(Mt::new(seed as u32, family == 11))),
            12 => Self::Subtractive(Subtractive::new(seed as u32)),
            _ => Self::Small(Small::new(family, seed)),
        }
    }

    fn draw(&mut self, mapping: u32, n: u32) -> u32 {
        match self {
            Self::Mt(t) => t.draw(mapping, n),
            Self::Subtractive(t) => (t.next() as f64 * (1.0 / 2147483647.0) * n as f64) as u32,
            Self::Small(t) => t.draw(mapping, n),
        }
    }
}

struct Kernel<'a> {
    family: u32,
    mapping: u32,
    stride: u32,
    direction: i32,
    xor: u32,
    draw_n: u32,
    threshold: u32,
    signs: u32,
    obs: &'a [Observation],
    affine: Vec<(u64, u64)>,
    last: u32,
    xors: &'a [u32],
    soft: Option<Soft<'a>>,
    sieve: Option<Sieve>,
}

impl Kernel<'_> {
    fn values(&self, seed: u64, length: usize) -> Vec<u32> {
        if let Some(l) = lcg(self.family) {
            return (0..length)
                .map(|p| {
                    let (a, c) =
                        affine(l, 1 + self.direction as i64 * self.stride as i64 * p as i64);
                    mapped(
                        ((a * seed + c) % l.m) >> l.shift,
                        l.m >> l.shift,
                        self.mapping,
                        self.draw_n,
                    ) ^ self.xor
                })
                .collect();
        }
        let mut g = Generator::new(self.family, seed);
        let mut out = Vec::with_capacity(length);
        for _ in 0..length {
            let v = g.draw(self.mapping, self.draw_n);
            out.push(if v == REJECTED { v } else { v ^ self.xor });
            for _ in 1..self.stride {
                g.draw(self.mapping, self.draw_n);
            }
        }
        if self.direction == -1 {
            out.reverse();
        }
        out
    }

    fn draw(
        &self,
        seed: u64,
        p: usize,
        generator: &mut Option<Generator>,
        cache: &mut Vec<u32>,
    ) -> u32 {
        if let Some(l) = lcg(self.family) {
            let (a, c) = self.affine[p];
            return mapped(
                ((a * seed + c) % l.m) >> l.shift,
                l.m >> l.shift,
                self.mapping,
                self.draw_n,
            );
        }
        let index = if self.direction == 1 {
            p
        } else {
            self.last as usize - p
        };
        while cache.len() <= index {
            let g = generator.get_or_insert_with(|| Generator::new(self.family, seed));
            cache.push(g.draw(self.mapping, self.draw_n));
            for _ in 1..self.stride {
                g.draw(self.mapping, self.draw_n);
            }
        }
        cache[index]
    }

    fn evaluate(&self, seed: u64, scratch: &mut Scratch) -> Vec<Hit> {
        if let Some(soft) = &self.soft {
            if self.sieve.as_ref().is_some_and(|s| !s.keeps(seed, scratch)) {
                return Vec::new();
            }
            return self.resultant(seed, soft);
        }
        let single = [self.xor];
        let xors = if self.xors.is_empty() { &single[..] } else { self.xors };
        let lanes = xors.len() * 2;
        let dead = self.threshold + 1;
        let mut errors: Vec<u32> = (0..lanes)
            .map(|k| if k % 2 == 1 && self.signs != 2 { dead } else { 0 })
            .collect();
        let (mut generator, mut cache) = (None, Vec::new());
        for obs in self.obs {
            let raw = self.raw(obs, seed, &mut generator, &mut cache);
            if raw.contains(&REJECTED) {
                return Vec::new();
            }
            let mut alive = false;
            for (x, &xor) in xors.iter().enumerate() {
                if errors[2 * x] > self.threshold && errors[2 * x + 1] > self.threshold {
                    continue;
                }
                let sum: i64 = (0..3)
                    .filter(|&j| obs.weights[j] != 0)
                    .map(|j| obs.weights[j] as i64 * (raw[j] ^ xor) as i64)
                    .sum();
                for (k, sign) in [(2 * x, 1), (2 * x + 1, -1)] {
                    let delta = sign * sum - obs.residue as i64;
                    errors[k] += if obs.modulus == 0 {
                        delta != 0
                    } else {
                        delta.rem_euclid(obs.modulus as i64) != 0
                    } as u32;
                    alive |= errors[k] <= self.threshold;
                }
            }
            if !alive {
                return Vec::new();
            }
        }
        errors
            .iter()
            .enumerate()
            .filter(|(_, e)| **e <= self.threshold)
            .map(|(k, &e)| Hit {
                state: seed,
                errors: e,
                sign: if k % 2 == 0 { 1 } else { -1 },
                xor: xors[k / 2],
                cos: 0,
                sin: 0,
            })
            .collect()
    }

    fn raw(
        &self,
        obs: &Observation,
        seed: u64,
        generator: &mut Option<Generator>,
        cache: &mut Vec<u32>,
    ) -> [u32; 3] {
        let mut raw = [0u32; 3];
        for j in 0..3 {
            if obs.weights[j] != 0 {
                raw[j] = self.draw(seed, obs.positions[j] as usize, generator, cache);
            }
        }
        raw
    }

    fn resultant(&self, seed: u64, soft: &Soft) -> Vec<Hit> {
        let single = [self.xor];
        let xors = if self.xors.is_empty() { &single[..] } else { self.xors };
        let lanes = xors.len() * 2;
        let (mut cos, mut sin) = (vec![0i64; lanes], vec![0i64; lanes]);
        let mut alive: Vec<bool> = (0..lanes).map(|k| k % 2 == 0 || self.signs == 2).collect();
        let n = self.obs.len() as i64;
        let scale = soft.cos[0] as i64;
        let target = soft.num * n * scale;
        let (mut generator, mut cache) = (None, Vec::new());
        for (i, obs) in self.obs.iter().enumerate() {
            let raw = self.raw(obs, seed, &mut generator, &mut cache);
            if raw.contains(&REJECTED) {
                return Vec::new();
            }
            let delta = soft.deltas[i] as i64;
            for (x, &xor) in xors.iter().enumerate() {
                if !alive[2 * x] && !alive[2 * x + 1] {
                    continue;
                }
                let pi: i64 = (0..3)
                    .filter(|&j| obs.weights[j] != 0)
                    .map(|j| obs.weights[j] as i64 * (raw[j] ^ xor) as i64)
                    .sum();
                for (k, at) in [(2 * x, delta - 8 * pi), (2 * x + 1, delta + 8 * pi)] {
                    if alive[k] {
                        let at = (at & soft.mask) as usize;
                        cos[k] += soft.cos[at] as i64;
                        sin[k] += soft.sin[at] as i64;
                    }
                }
            }
            // A lane is dropped only when even every remaining term aligned
            // cannot lift R to the gate: R + rest*A < (num/den) n A.
            let rest = n - 1 - i as i64;
            let left = target - soft.den * rest * scale;
            if left > 0 {
                let mut any = false;
                for k in 0..lanes {
                    if alive[k] {
                        let r2 = cos[k] * cos[k] + sin[k] * sin[k];
                        alive[k] = soft.den * soft.den * r2 >= left * left;
                    }
                    any |= alive[k];
                }
                if !any {
                    return Vec::new();
                }
            }
        }
        (0..lanes)
            .filter(|&k| {
                alive[k]
                    && soft.den * soft.den * (cos[k] * cos[k] + sin[k] * sin[k]) >= target * target
            })
            .map(|k| Hit {
                state: seed,
                errors: 0,
                sign: if k % 2 == 0 { 1 } else { -1 },
                xor: xors[k / 2],
                cos: cos[k],
                sin: sin[k],
            })
            .collect()
    }
}

fn soft(req: &ScanRequest, count: usize) -> Result<Option<Soft<'_>>, ()> {
    if req.deltas.is_null() {
        return Ok(None);
    }
    let period = req.period as usize;
    if !matches!(period, 128 | 256 | 512 | 1024)
        || req.cos.is_null()
        || req.sin.is_null()
        || req.rho_den == 0
        || req.rho_num == 0
        || req.rho_num > req.rho_den
        || count == 0
    {
        return Err(());
    }
    let soft = unsafe {
        Soft {
            deltas: slice::from_raw_parts(req.deltas, count),
            cos: slice::from_raw_parts(req.cos, period),
            sin: slice::from_raw_parts(req.sin, period),
            mask: period as i64 - 1,
            num: req.rho_num as i64,
            den: req.rho_den as i64,
        }
    };
    // The pruning bound needs every term no longer than A = cos[0].
    let scale = soft.cos[0];
    if scale <= 0
        || scale > 1 << 20
        || soft.deltas.iter().any(|&d| d as usize >= period)
        || soft.cos.iter().chain(soft.sin).any(|&v| v.abs() > scale)
    {
        return Err(());
    }
    Ok(Some(soft))
}

/// Resultant mode for an LCG, as a sieve ahead of the reference kernel,
/// `Kernel::resultant`. A state is dropped only when every lane fails one of the
/// reference kernel's own pruning tests at some term, so it would report nothing;
/// the reference kernel rescores every state kept, which makes the hit set
/// exactly its own.
/// Lane sums accumulate exactly in i32, from one table row per
/// observation indexed by the weighted draws mod m.
struct Sieve {
    lcg: Lcg,
    mapping: u32,
    draw_n: u32,
    mask: u32,
    coeffs: Vec<(u64, u64)>,
    terms: Vec<Term>,
    rows: Vec<[[i32; 4]; 128]>,
    xors: Vec<u32>,
    lanes: u8,
    den2: i64,
    gates: Vec<i64>,
}

struct Term {
    slots: [usize; 3],
    weights: [u32; 3],
    drawn: usize,
}

#[derive(Default)]
struct Scratch {
    draws: Vec<u32>,
    sums: Vec<[i32; 4]>,
    alive: Vec<u8>,
    live: Vec<usize>,
}

impl Sieve {
    fn new(k: &Kernel, soft: &Soft) -> Option<Self> {
        let lcg = lcg(k.family)?;
        let n = k.obs.len() as i64;
        let scale = soft.cos[0] as i64;
        // Sums stay exact in i32, and the reference's squares cannot overflow.
        let bound = soft.den as i128 * (n * scale) as i128;
        if n * scale > i32::MAX as i64 || 2 * bound * bound >= i64::MAX as i128 {
            return None;
        }
        let (period, mask) = (soft.cos.len(), soft.cos.len() as u32 / 8 - 1);
        let (mut positions, mut index) = (Vec::<u32>::new(), vec![None; k.last as usize + 1]);
        let mut terms = Vec::with_capacity(k.obs.len());
        for o in k.obs {
            let mut slot = |p: u32| {
                *index[p as usize].get_or_insert_with(|| {
                    positions.push(p);
                    positions.len() - 1
                })
            };
            let first = (0..3).find(|&j| o.weights[j] != 0)?;
            let any = slot(o.positions[first]);
            let slots = [0, 1, 2].map(|j| if o.weights[j] != 0 { slot(o.positions[j]) } else { any });
            terms.push(Term {
                slots,
                weights: o.weights.map(|w| w as u32),
                drawn: positions.len(),
            });
        }
        let rows = soft
            .deltas
            .iter()
            .map(|&d| {
                let mut row = [[0; 4]; 128];
                for (r, e) in row.iter_mut().take(mask as usize + 1).enumerate() {
                    let (lo, hi) = ((d as usize + period - 8 * r) % period, (d as usize + 8 * r) % period);
                    *e = [soft.cos[lo], soft.sin[lo], soft.cos[hi], soft.sin[hi]];
                }
                row
            })
            .collect();
        let target = soft.num * n * scale;
        let gates = (0..n)
            .map(|i| {
                let left = target - soft.den * (n - 1 - i) * scale;
                if left > 0 { left * left } else { 0 }
            })
            .collect();
        let single = [k.xor];
        Some(Self {
            lcg,
            mapping: k.mapping,
            draw_n: k.draw_n,
            mask,
            coeffs: positions.iter().map(|&p| k.affine[p as usize]).collect(),
            terms,
            rows,
            xors: if k.xors.is_empty() { &single[..] } else { k.xors }.iter().map(|x| x & mask).collect(),
            lanes: if k.signs == 2 { 3 } else { 1 },
            den2: soft.den * soft.den,
            gates,
        })
    }

    fn scratch(&self) -> Scratch {
        Scratch {
            draws: vec![0; self.coeffs.len()],
            sums: vec![[0; 4]; self.xors.len()],
            alive: vec![0; self.xors.len()],
            live: Vec::with_capacity(self.xors.len()),
        }
    }

    fn draw(&self, seed: u64, (a, c): (u64, u64)) -> u32 {
        let l = self.lcg;
        let raw = if l.m.is_power_of_two() {
            (a * seed + c) & (l.m - 1)
        } else {
            (a * seed + c) % l.m
        };
        mapped(raw >> l.shift, l.m >> l.shift, self.mapping, self.draw_n) & self.mask
    }

    fn keeps(&self, seed: u64, s: &mut Scratch) -> bool {
        s.sums.fill([0; 4]);
        s.alive.fill(self.lanes);
        s.live.clear();
        s.live.extend(0..self.xors.len());
        let mut drawn = 0;
        for ((t, row), &gate) in self.terms.iter().zip(&self.rows).zip(&self.gates) {
            for slot in drawn..t.drawn {
                s.draws[slot] = self.draw(seed, self.coeffs[slot]);
            }
            drawn = t.drawn;
            let d = t.slots.map(|j| s.draws[j]);
            for &x in &s.live {
                let v = self.xors[x];
                let r = (0..3).fold(0u32, |r, j| r.wrapping_add(t.weights[j].wrapping_mul(d[j] ^ v)));
                let e = row[(r & self.mask) as usize];
                for (sum, e) in s.sums[x].iter_mut().zip(e) {
                    *sum += e;
                }
            }
            if gate > 0 {
                // Branch-free: whether a lane clears the gate is a coin toss.
                let mut kept = 0;
                for at in 0..s.live.len() {
                    let x = s.live[at];
                    let [c, sn, cm, sm] = s.sums[x].map(|v| v as i64);
                    let short = |r2: i64| (self.den2 * r2 < gate) as u8;
                    s.alive[x] &= !(short(c * c + sn * sn) | short(cm * cm + sm * sm) << 1);
                    s.live[kept] = x;
                    kept += (s.alive[x] != 0) as usize;
                }
                if kept == 0 {
                    return false;
                }
                s.live.truncate(kept);
            }
        }
        true
    }
}

fn kernel<'a>(req: &'a ScanRequest, obs: &'a [Observation]) -> Option<Kernel<'a>> {
    let last = obs
        .iter()
        .flat_map(|o| o.positions.iter().zip(o.weights))
        .filter(|(_, w)| *w != 0)
        .map(|(&p, _)| p)
        .max()
        .unwrap_or(0);
    if last > 1_000_000 || req.length > 1_000_001 {
        return None;
    }
    let coeffs = match lcg(req.family) {
        Some(l) => (0..=last)
            .map(|p| affine(l, 1 + req.direction as i64 * req.stride as i64 * p as i64))
            .collect(),
        None => Vec::new(),
    };
    let mut kernel = Kernel {
        family: req.family,
        mapping: req.mapping,
        stride: req.stride,
        direction: req.direction,
        xor: req.xor,
        draw_n: req.draw_n,
        threshold: req.threshold,
        signs: req.signs,
        obs,
        affine: coeffs,
        last,
        xors: if req.xor_count == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(req.xors, req.xor_count) }
        },
        soft: soft(req, obs.len()).ok()?,
        sieve: None,
    };
    if req.values.is_null() {
        kernel.sieve = kernel.soft.as_ref().and_then(|soft| Sieve::new(&kernel, soft));
    }
    Some(kernel)
}

fn scan_run(req: &ScanRequest, obs: &[Observation]) -> Option<Vec<Hit>> {
    let kernel = kernel(req, obs)?;
    if !req.values.is_null() {
        if req.hi != req.lo + 1 {
            return None;
        }
        let values = kernel.values(req.lo, req.length);
        unsafe { slice::from_raw_parts_mut(req.values, req.length) }.copy_from_slice(&values);
        return Some(Vec::new());
    }
    if obs.is_empty() {
        return None;
    }
    let step = (req.hi - req.lo).div_ceil(req.threads as u64);
    let (kernel, capacity) = (&kernel, req.capacity);
    thread::scope(|scope| {
        let workers: Vec<_> = (0..req.threads as u64)
            .map(|t| {
                let lo = req.lo + t * step;
                let hi = req.hi.min(lo + step);
                scope.spawn(move || {
                    let mut scratch = kernel.sieve.as_ref().map(Sieve::scratch).unwrap_or_default();
                    (lo..hi)
                        .flat_map(|s| kernel.evaluate(s, &mut scratch))
                        .take(capacity + 1)
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut hits = Vec::new();
        for w in workers {
            hits.extend(w.join().ok()?);
        }
        Some(hits)
    })
}

/// Exhausts seeds lo..hi of one generator hypothesis against the observations,
/// or with `values` set, writes `length` draws from seed `lo` (hi = lo + 1).
/// Returns the survivor count, which may exceed `capacity`; only `capacity`
/// hits are written.
///
/// # Safety
/// `request` must point to an initialized `ScanRequest` whose buffers match
/// their declared lengths, with `hits` and `values` exclusively borrowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tablefit_scan(abi: u32, request: *const ScanRequest, bytes: usize) -> i64 {
    guarded(abi, bytes, size_of::<ScanRequest>(), || {
        if request.is_null() {
            return INVALID;
        }
        let r = unsafe { &*request };
        let valid_mapping = match r.family {
            0..=8 => r.mapping <= 7,
            10 | 11 => matches!(r.mapping, 7..=10),
            12 => matches!(r.mapping, 12 | 13),
            13..=15 => r.mapping <= 7 || r.mapping == 14,
            _ => false,
        };
        let limit = lcg(r.family).map(|l| l.m).unwrap_or(1 << 32);
        if !valid_mapping
            || r.lo >= r.hi
            || r.hi > limit
            || r.threads == 0
            || r.threads > MAX_THREADS
            || r.stride == 0
            || r.stride > 1_000_000
            || !matches!(r.direction, -1 | 1)
            || r.draw_n < 2
            || r.draw_n > 65536
            || r.threshold == u32::MAX
            || !matches!(r.signs, 1 | 2)
            || (r.count > 0 && r.observations.is_null())
            || (r.capacity > 0 && r.hits.is_null())
            || (r.length > 0 && r.values.is_null())
            || (r.xor_count > 0 && (r.xors.is_null() || r.xor_count > 128))
        {
            return INVALID;
        }
        let obs = if r.count == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(r.observations, r.count) }
        };
        if obs
            .iter()
            .any(|o| o.modulus == 1 || o.weights.iter().all(|&w| w == 0))
        {
            return INVALID;
        }
        match scan_run(r, obs) {
            Some(hits) => {
                let n = hits.len().min(r.capacity);
                if n > 0 {
                    unsafe { slice::from_raw_parts_mut(r.hits, n) }.copy_from_slice(&hits[..n]);
                }
                hits.len() as i64
            }
            None => INVALID,
        }
    })
}

// ---------------------------------------------------------------------------
// Weight-6 check search. A check is six distinct slots whose bits XOR to zero
// in every frame. Each one splits uniquely into its three lowest slots and its
// three highest, so a 3+3 collision of triple signatures with max(low) <
// min(high) finds every check exactly once in O(slots^3).
//
// Triples are hashed by a key linear in the frame bits (so equal signatures
// give equal keys), grouped by a partition of that key, and searched in passes
// that each hold at most `memory` bytes of 16-byte triple entries.

const MAX_SLOTS: usize = 2048;
const MAX_WORDS: usize = 64;
const ENTRY_BYTES: usize = size_of::<(u64, u64)>();
const PARTITION_BITS: u32 = 16;
const PARTITIONS: usize = 1 << PARTITION_BITS;

#[repr(C)]
pub struct ChecksRequest {
    values: *const u64,
    slots: usize,
    words: usize,
    frames: usize,
    exclude: *const u8,
    threads: u32,
    memory: usize,
    checks: *mut u32,
    capacity: usize,
}

struct Problem<'a> {
    values: &'a [u64],
    words: usize,
    slots: usize,
    exclude: Option<&'a [u8]>,
    keys: Vec<u64>,
}

fn partition(key: u64) -> usize {
    (key.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - PARTITION_BITS)) as usize
}

fn pack(a: usize, b: usize, c: usize) -> u64 {
    (a as u64) << 32 | (b as u64) << 16 | c as u64
}

fn unpack(t: u64) -> [usize; 3] {
    [
        (t >> 32) as usize,
        (t >> 16 & 0xffff) as usize,
        (t & 0xffff) as usize,
    ]
}

impl<'a> Problem<'a> {
    fn new(values: &'a [u64], words: usize, slots: usize, exclude: Option<&'a [u8]>) -> Self {
        let keys = values
            .chunks_exact(words)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .fold(0, |k, (w, &v)| k ^ v.rotate_left((23 * w % 64) as u32))
            })
            .collect();
        Self {
            values,
            words,
            slots,
            exclude,
            keys,
        }
    }

    fn excluded(&self, i: usize, j: usize) -> bool {
        self.exclude.is_some_and(|x| x[i * self.slots + j] != 0)
    }

    fn triples(&self, a: usize, mut emit: impl FnMut(u64, u64)) {
        let s = self.slots;
        for b in a + 1..s {
            if self.excluded(a, b) {
                continue;
            }
            let kab = self.keys[a] ^ self.keys[b];
            for c in b + 1..s {
                if self.excluded(a, c) || self.excluded(b, c) {
                    continue;
                }
                emit(kab ^ self.keys[c], pack(a, b, c));
            }
        }
    }

    fn check(&self, low: [usize; 3], high: [usize; 3]) -> bool {
        if low
            .iter()
            .any(|&i| high.iter().any(|&j| self.excluded(i, j)))
        {
            return false;
        }
        (0..self.words).all(|w| {
            low.iter()
                .chain(&high)
                .fold(0, |x, &i| x ^ self.values[i * self.words + w])
                == 0
        })
    }
}

struct Table(*mut (u64, u64));
unsafe impl Sync for Table {}

impl Table {
    // Each thread writes only the cells its own histogram reserved.
    unsafe fn put(&self, at: usize, entry: (u64, u64)) {
        unsafe { self.0.add(at).write(entry) }
    }
}

fn collide(
    p: &Problem,
    run: &[(u64, u64)],
    found: &AtomicUsize,
    capacity: usize,
    out: &mut Vec<[u32; 6]>,
) -> bool {
    for (x, &(_, tx)) in run.iter().enumerate() {
        let low = unpack(tx);
        let rest = &run[x + 1..];
        let first = rest.partition_point(|&(_, ty)| unpack(ty)[0] <= low[2]);
        for &(_, ty) in &rest[first..] {
            let high = unpack(ty);
            if p.check(low, high) {
                if found.fetch_add(1, Ordering::Relaxed) >= capacity {
                    return false;
                }
                let mut six = [0u32; 6];
                for (k, &i) in low.iter().chain(&high).enumerate() {
                    six[k] = i as u32;
                }
                out.push(six);
            }
        }
    }
    true
}

fn search(
    p: &Problem,
    threads: usize,
    memory: usize,
    capacity: usize,
) -> Result<Vec<[u32; 6]>, i64> {
    // Round-robin first slots balance the triangular triple counts.
    let firsts = |t: usize| (t..p.slots).step_by(threads);
    let histograms: Vec<Vec<u64>> = thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut h = vec![0u64; PARTITIONS];
                    for a in firsts(t) {
                        p.triples(a, |key, _| h[partition(key)] += 1);
                    }
                    h
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let totals: Vec<u64> = (0..PARTITIONS)
        .map(|q| histograms.iter().map(|h| h[q]).sum())
        .collect();
    let room = (memory / ENTRY_BYTES) as u64;
    if totals.iter().any(|&n| n > room) {
        return Err(MEMORY);
    }
    let mut passes = Vec::new();
    let (mut start, mut held) = (0, 0);
    for (q, &n) in totals.iter().enumerate() {
        if held + n > room {
            passes.push(start..q);
            (start, held) = (q, 0);
        }
        held += n;
    }
    passes.push(start..PARTITIONS);

    let found = AtomicUsize::new(0);
    let overflow = AtomicBool::new(false);
    let mut checks = Vec::new();
    for pass in passes {
        let sizes = &totals[pass.clone()];
        let length = sizes.iter().sum::<u64>() as usize;
        if length == 0 {
            continue;
        }
        let mut offsets = Vec::with_capacity(sizes.len() + 1);
        offsets.push(0usize);
        for &n in sizes {
            offsets.push(offsets.last().unwrap() + n as usize);
        }
        let mut entries = vec![(0u64, 0u64); length];
        let table = Table(entries.as_mut_ptr());
        let (table, pass, offsets, histograms) = (&table, &pass, &offsets, &histograms);
        thread::scope(|scope| {
            for t in 0..threads {
                scope.spawn(move || {
                    let mut cursor: Vec<usize> = pass
                        .clone()
                        .map(|q| {
                            offsets[q - pass.start]
                                + histograms[..t].iter().map(|h| h[q] as usize).sum::<usize>()
                        })
                        .collect();
                    for a in firsts(t) {
                        p.triples(a, |key, triple| {
                            let q = partition(key);
                            if pass.contains(&q) {
                                let at = &mut cursor[q - pass.start];
                                unsafe { table.put(*at, (key, triple)) };
                                *at += 1;
                            }
                        });
                    }
                });
            }
        });
        let mut parts: Vec<Vec<&mut [(u64, u64)]>> = (0..threads).map(|_| Vec::new()).collect();
        let mut rest = entries.as_mut_slice();
        for (k, &n) in sizes.iter().enumerate() {
            let (part, tail) = rest.split_at_mut(n as usize);
            parts[k % threads].push(part);
            rest = tail;
        }
        let (found, overflow) = (&found, &overflow);
        let results: Vec<Vec<[u32; 6]>> = thread::scope(|scope| {
            let workers: Vec<_> = parts
                .into_iter()
                .map(|mine| {
                    scope.spawn(move || {
                        let mut out = Vec::new();
                        for part in mine {
                            if overflow.load(Ordering::Relaxed) {
                                break;
                            }
                            part.sort_unstable();
                            for run in part.chunk_by(|x, y| x.0 == y.0).filter(|r| r.len() > 1) {
                                if !collide(p, run, found, capacity, &mut out) {
                                    overflow.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        out
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        if overflow.load(Ordering::Relaxed) {
            return Err(CAPACITY);
        }
        checks.extend(results.into_iter().flatten());
    }
    checks.sort_unstable();
    Ok(checks)
}

/// Finds every set of six distinct slots whose bits XOR to zero in every frame
/// and that holds no excluded pair. `values` is slots x words little-endian
/// frame bitmaps (frame f at bit f % 64 of word f / 64; bits at or past
/// `frames` must be zero); `exclude`, if not null, is a slots x slots byte
/// matrix whose nonzero upper-triangle cell (i < j) forbids slots i and j
/// together. Writes ascending slot sextuples in lexicographic order and returns
/// their count; -4 when there are more than `capacity`; -5 when the triples of
/// one key partition alone need more than `memory` bytes at 16 bytes each.
/// Limits: 2048 slots, 4096 frames.
///
/// # Safety
/// `request` must point to an initialized `ChecksRequest` whose buffers match
/// their declared extents, with `checks` (capacity x 6) exclusively borrowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tablefit_checks(
    abi: u32,
    request: *const ChecksRequest,
    bytes: usize,
) -> i64 {
    guarded(abi, bytes, size_of::<ChecksRequest>(), || {
        if request.is_null() {
            return INVALID;
        }
        let r = unsafe { &*request };
        if r.slots > MAX_SLOTS
            || r.frames == 0
            || r.words != r.frames.div_ceil(64)
            || r.words > MAX_WORDS
            || r.values.is_null()
            || r.threads == 0
            || r.threads > MAX_THREADS
            || r.memory < ENTRY_BYTES
            || (r.capacity > 0 && r.checks.is_null())
        {
            return INVALID;
        }
        let values = unsafe { slice::from_raw_parts(r.values, r.slots * r.words) };
        let tail = if r.frames % 64 == 0 {
            0
        } else {
            !0u64 << (r.frames % 64)
        };
        if values
            .chunks_exact(r.words)
            .any(|row| row[r.words - 1] & tail != 0)
        {
            return INVALID;
        }
        let exclude = (!r.exclude.is_null())
            .then(|| unsafe { slice::from_raw_parts(r.exclude, r.slots * r.slots) });
        let problem = Problem::new(values, r.words, r.slots, exclude);
        match search(&problem, r.threads as usize, r.memory, r.capacity) {
            Ok(checks) => {
                if !checks.is_empty() {
                    unsafe { slice::from_raw_parts_mut(r.checks, checks.len() * 6) }
                        .copy_from_slice(checks.as_flattened());
                }
                checks.len() as i64
            }
            Err(code) => code,
        }
    })
}

// ---------------------------------------------------------------------------

/// Returns the ABI this library implements.
#[unsafe(no_mangle)]
pub extern "C" fn tablefit_abi() -> u32 {
    ABI
}

fn brute_checks(p: &Problem) -> Vec<[u32; 6]> {
    let s = p.slots;
    let mut out = Vec::new();
    for a in 0..s {
        for b in a + 1..s {
            for c in b + 1..s {
                for d in c + 1..s {
                    for e in d + 1..s {
                        for f in e + 1..s {
                            let six = [a, b, c, d, e, f];
                            let free =
                                (0..6).all(|i| (i + 1..6).all(|j| !p.excluded(six[i], six[j])));
                            let zero = (0..p.words).all(|w| {
                                six.iter().fold(0, |x, &i| x ^ p.values[i * p.words + w]) == 0
                            });
                            if free && zero {
                                out.push(six.map(|i| i as u32));
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn self_test() -> i32 {
    // Published known answers: the 10000th output from the default seed of
    // minstd_rand0, minstd_rand and mt19937 (C++ [rand.predef]).
    for (family, expected) in [(3, 1043618065u64), (4, 399268537)] {
        let l = lcg(family).unwrap();
        let (a, c) = affine(l, 10000);
        if (a + c) % l.m != expected {
            return 1;
        }
    }
    let mut mt = Mt::new(5489, false);
    for _ in 1..10000 {
        mt.next();
    }
    if mt.next() != 4123659995 {
        return 2;
    }

    let (slots, frames) = (14usize, 70usize);
    let words = frames.div_ceil(64);
    let mut seed = 7u64;
    let mut values: Vec<u64> = (0..slots * words).map(|_| splitmix(&mut seed)).collect();
    for row in 0..slots {
        values[row * words + words - 1] &= (1u64 << (frames % 64)) - 1;
    }
    for w in 0..words {
        values[13 * words + w] = [1, 4, 6, 9, 11]
            .iter()
            .fold(0, |x, &i| x ^ values[i * words + w]);
        values[12 * words + w] = [0, 2, 3, 5, 7]
            .iter()
            .fold(0, |x, &i| x ^ values[i * words + w]);
    }
    let mut exclude = vec![0u8; slots * slots];
    exclude[2 * slots + 3] = 1;
    for (ex, planted) in [(None, 2), (Some(exclude.as_slice()), 1)] {
        let p = Problem::new(&values, words, slots, ex);
        let expected = brute_checks(&p);
        if expected.len() != planted {
            return 3;
        }
        for (threads, memory) in [(1, 1 << 20), (3, 64 * ENTRY_BYTES)] {
            if search(&p, threads, memory, 64).as_ref() != Ok(&expected) {
                return 4;
            }
        }
    }
    0
}

/// Runs the library's known-answer checks; 0 means every one passed.
#[unsafe(no_mangle)]
pub extern "C" fn tablefit_self_test() -> i32 {
    catch_unwind(self_test).unwrap_or(PANIC as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Case {
        family: u32,
        xor: u32,
        mapping: u32,
        stride: u32,
        direction: i32,
        signs: u32,
        rho: (u32, u32),
        xors: Vec<u32>,
        obs: Vec<Observation>,
        deltas: Vec<u32>,
        cos: Vec<i32>,
        sin: Vec<i32>,
    }

    fn rows(hits: &[Hit]) -> Vec<(u64, i32, u32, i64, i64)> {
        hits.iter().map(|h| (h.state, h.sign, h.xor, h.cos, h.sin)).collect()
    }

    fn tables(period: usize) -> (Vec<i32>, Vec<i32>) {
        let at = |f: fn(f64) -> f64, k: usize| {
            (4096.0 * f(std::f64::consts::TAU * k as f64 / period as f64)).round_ties_even() as i32
        };
        ((0..period).map(|k| at(f64::cos, k)).collect(), (0..period).map(|k| at(f64::sin, k)).collect())
    }

    fn draws(mapping: u32, stride: u32, direction: i32, seed: u64, length: usize) -> Vec<u32> {
        let l = lcg(0).unwrap();
        (0..length as i64)
            .map(|p| {
                let (a, c) = affine(l, 1 + direction as i64 * stride as i64 * p);
                mapped((a * seed + c) % l.m, l.m, mapping, 129)
            })
            .collect()
    }

    impl Case {
        fn new(mapping: u32, stride: u32, direction: i32, cols: &[u32], rho: (u32, u32)) -> Self {
            let (cos, sin) = tables(256);
            Self {
                family: 0,
                xor: 0,
                mapping,
                stride,
                direction,
                signs: 2,
                rho,
                xors: (0..16).collect(),
                obs: cols
                    .iter()
                    .map(|&c| Observation {
                        positions: [c, c + 1, 0],
                        weights: [-1, 1, 0],
                        residue: 0,
                        modulus: 32,
                    })
                    .collect(),
                deltas: vec![0; cols.len()],
                cos,
                sin,
            }
        }

        // Increments of `seed` under XOR x and `sign`, each moved by `noise(i)` eighths.
        fn plant(&mut self, seed: u64, x: u32, sign: i64, mut noise: impl FnMut(usize) -> i64) {
            let last = self.obs.iter().map(|o| o.positions[1]).max().unwrap() as usize;
            let v = draws(self.mapping, self.stride, self.direction, seed, last + 1);
            let period = self.cos.len() as i64;
            for (i, o) in self.obs.iter().enumerate() {
                let [a, b, _] = o.positions.map(|p| (v[p as usize] ^ x) as i64);
                self.deltas[i] = (8 * sign * (b - a) + noise(i)).rem_euclid(period) as u32;
            }
        }

        fn request(&self, lo: u64, hi: u64) -> ScanRequest {
            ScanRequest {
                family: self.family,
                mapping: self.mapping,
                stride: self.stride,
                direction: self.direction,
                xor: self.xor,
                draw_n: 129,
                threshold: 0,
                threads: 1,
                lo,
                hi,
                observations: self.obs.as_ptr(),
                count: self.obs.len(),
                hits: std::ptr::null_mut(),
                capacity: 0,
                values: std::ptr::null_mut(),
                length: 0,
                signs: self.signs,
                xors: self.xors.as_ptr(),
                xor_count: self.xors.len(),
                deltas: self.deltas.as_ptr(),
                cos: self.cos.as_ptr(),
                sin: self.sin.as_ptr(),
                period: self.cos.len() as u32,
                rho_num: self.rho.0,
                rho_den: self.rho.1,
            }
        }

        /// Asserts the sieved kernel's hits equal the reference's on every
        /// state in lo..hi and returns the reference's hits.
        fn compare(&self, lo: u64, hi: u64) -> Vec<(u64, i32, u32, i64, i64)> {
            let req = self.request(lo, hi);
            let k = kernel(&req, &self.obs).unwrap();
            let soft = k.soft.as_ref().unwrap();
            let mut scratch = k.sieve.as_ref().expect("the sieve applies").scratch();
            let mut all = Vec::new();
            for seed in lo..hi {
                let want = rows(&k.resultant(seed, soft));
                assert_eq!(rows(&k.evaluate(seed, &mut scratch)), want, "state {seed}");
                all.extend(want);
            }
            all
        }
    }

    fn rng(seed: u64) -> impl FnMut(u64) -> u64 {
        let mut s = seed;
        move |n| splitmix(&mut s) % n
    }

    fn sparse(next: &mut impl FnMut(u64) -> u64, n: usize, span: u64) -> Vec<u32> {
        let mut cols: Vec<u32> = Vec::new();
        while cols.len() < n {
            let c = next(span) as u32;
            if !cols.contains(&c) {
                cols.push(c);
            }
        }
        cols.sort();
        cols
    }

    #[test]
    fn sieve_matches_reference_across_tier_one_with_a_planted_state() {
        let mut next = rng(1122);
        let configs: Vec<_> = (0..7)
            .flat_map(|m| [1, 4, 409, 471].map(|s| (m, s)))
            .flat_map(|(m, s)| [1, -1].map(|d| (m, s, d)))
            .collect();
        let cases: Vec<_> = configs
            .iter()
            .map(|&(mapping, stride, direction)| {
                let mut case = Case::new(mapping, stride, direction, &sparse(&mut next, 60, 393), (17, 20));
                let lo = next(1 << (24 - 18)) << 18;
                let (seed, x, sign) = (lo + next(1 << 18), next(16) as u32, [1, -1][next(2) as usize]);
                let noise: Vec<i64> = (0..60).map(|_| next(5) as i64 - 2).collect();
                case.plant(seed, x, sign, |i| if i % 15 == 7 { next(256) as i64 } else { noise[i] });
                (case, lo, seed, x, sign as i32)
            })
            .collect();
        thread::scope(|scope| {
            for chunk in cases.chunks(cases.len().div_ceil(4)) {
                scope.spawn(move || {
                    for (case, lo, seed, x, sign) in chunk {
                        let hits = case.compare(*lo, lo + (1 << 18));
                        assert!(hits.iter().any(|h| (h.0, h.1, h.2) == (*seed, *sign, *x)));
                    }
                });
            }
        });
    }

    #[test]
    fn sieve_matches_reference_on_random_increments_at_low_rho() {
        let mut next = rng(7);
        for (n, mapping, stride, direction) in [(11, 0, 1, 1), (12, 1, 4, -1), (12, 4, 409, 1), (13, 6, 471, -1)] {
            let mut case = Case::new(mapping, stride, direction, &sparse(&mut next, n, 40), (1, 2));
            case.deltas = (0..n).map(|_| next(256) as u32).collect();
            let lo = next(1 << (24 - 16)) << 16;
            assert!(!case.compare(lo, lo + (1 << 16)).is_empty());
        }
    }

    #[test]
    fn sieve_matches_reference_when_terms_exceed_the_scale() {
        let mut next = rng(41);
        for signs in [1, 2] {
            let mut case = Case::new(2, 1, 1, &sparse(&mut next, 14, 30), (3, 5));
            case.signs = signs;
            case.cos = (0..256).map(|k| if k == 0 { 4096 } else { next(8193) as i32 - 4096 }).collect();
            case.sin = (0..256).map(|_| next(8193) as i32 - 4096).collect();
            case.deltas = (0..14).map(|_| next(256) as u32).collect();
            assert!(!case.compare(1 << 20, (1 << 20) + (1 << 16)).is_empty());
        }
    }

    #[test]
    fn sieve_keeps_a_lane_exactly_on_the_gate_at_every_term() {
        // At rho = (n - 1)/n with every term aligned on A but one, R reaches the
        // gate exactly from that term on, final gate included; one unit short fails.
        let n = 40;
        let mut next = rng(3);
        let cols = sparse(&mut next, n, 120);
        let (seed, x) = (0x5a5a5a, 9);
        for i in 0..n {
            for (offset, hit) in [(1, true), (2, false)] {
                let mut case = Case::new(3, 1, 1, &cols, (n as u32 - 1, n as u32));
                (case.cos[1], case.sin[1], case.cos[2], case.sin[2]) = (0, 0, -1, 0);
                case.plant(seed, x, 1, |j| if j == i { offset } else { 0 });
                let hits = case.compare(seed - 64, seed + 64);
                assert_eq!(hits.iter().any(|h| (h.0, h.1, h.2) == (seed, 1, x)), hit, "term {i}");
            }
        }
    }

    #[test]
    fn sieve_matches_reference_across_families_periods_and_shapes() {
        let mut next = rng(99);
        for (family, period) in [(1, 128), (2, 256), (3, 512), (4, 1024), (0, 1024)] {
            let cols = sparse(&mut next, 12, 40);
            let mut case = Case::new(next(8) as u32, 1 + next(5) as u32, [1, -1][next(2) as usize], &cols, (1, 2));
            case.family = family;
            (case.cos, case.sin) = tables(period);
            case.deltas = (0..12).map(|_| next(period as u64) as u32).collect();
            case.xors = vec![0, 3, period as u32 / 8 + 5, 200, 1 << 20];
            let (a, b) = (cols[4], cols[7]);
            (case.obs[4].positions, case.obs[4].weights) = ([a, a + 7, a + 1], [-1, 0, 1]);
            (case.obs[7].positions, case.obs[7].weights) = ([b, b + 1, b + 2], [1, -2, 1]);
            let lo = next(1 << 20);
            assert!(!case.compare(lo, lo + 4096).is_empty(), "family {family}");
            (case.xors, case.xor) = (Vec::new(), period as u32 / 8 + 9);
            assert!(!case.compare(lo, lo + 4096).is_empty(), "family {family}, one XOR");
        }
    }

    #[test]
    fn sieve_steps_aside_when_sums_could_overflow_and_threads_split_the_scan() {
        let mut next = rng(5);
        let mut wide = Case::new(0, 1, 1, &sparse(&mut next, 16, 40), (1, 1 << 20));
        wide.deltas = (0..16).map(|_| next(256) as u32).collect();
        let req = wide.request(0, 256);
        assert!(kernel(&req, &wide.obs).unwrap().sieve.is_none());

        let mut case = Case::new(1, 4, -1, &sparse(&mut next, 12, 40), (1, 2));
        case.deltas = (0..12).map(|_| next(256) as u32).collect();
        let (lo, hi) = (1 << 16, (1 << 16) + 6000);
        let want = case.compare(lo, hi);
        let mut req = case.request(lo, hi);
        (req.threads, req.capacity) = (3, 1 << 20);
        assert!(!want.is_empty());
        assert_eq!(rows(&scan_run(&req, &case.obs).unwrap()), want);
    }

    #[test]
    fn a_rejection_draw_that_never_lands_below_n_is_rejected_in_bounded_tries() {
        for mapping in [9, 10] {
            let mut tries = 0;
            let never = || {
                tries += 1;
                u32::MAX
            };
            assert_eq!(rejection_draw(never, mapping, 129), REJECTED);
            assert_eq!(tries, REJECTION_TRIES);
            let mut raws = [u32::MAX, u32::MAX, 5 << 24 | 5].into_iter();
            assert_eq!(rejection_draw(|| raws.next().unwrap(), mapping, 129), 5);
        }
    }
}
