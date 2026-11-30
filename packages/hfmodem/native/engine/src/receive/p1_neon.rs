// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

#![allow(unsafe_code)]
// NEON pointer loads/stores and FPCR/FPSCR reads and VFP scalar instructions have no safe std API.

use super::p1_tones::{Pair, PushState};

pub fn available() -> bool {
    #[cfg(all(target_arch = "arm", target_os = "linux"))]
    {
        unsafe extern "C" {
            fn getauxval(kind: usize) -> usize;
        }
        // SAFETY: Linux AT_HWCAP is a read-only process capability query.
        return unsafe { getauxval(16) & (1 << 12) != 0 };
    }
    #[cfg(not(all(target_arch = "arm", target_os = "linux")))]
    {
        cfg!(target_arch = "aarch64")
    }
}

pub fn check_environment() -> Result<(), &'static str> {
    #[cfg(target_arch = "aarch64")]
    {
        let control: u64;
        // SAFETY: reading FPCR does not alter the caller's floating point environment.
        unsafe {
            core::arch::asm!("mrs {c}, fpcr", c = out(reg) control, options(nomem, nostack));
        }
        if control & ((3 << 22) | (1 << 24) | 3) != 0 {
            return Err("P1 arithmetic requires FPCR round-to-nearest and gradual underflow");
        }
    }
    #[cfg(target_arch = "arm")]
    {
        let control: u32;
        // SAFETY: the hard-float ARMv7 target provides VFP FPSCR.
        unsafe {
            core::arch::asm!("vmrs {c}, fpscr", c = out(reg) control, options(nomem, nostack));
        }
        if control & ((3 << 22) | (1 << 24)) != 0 {
            return Err("P1 arithmetic requires FPSCR round-to-nearest and gradual VFP underflow");
        }
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use super::{Pair, PushState};
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn load(p: Pair) -> float32x4_t {
        unsafe { vld1q_f32(p.as_ptr().cast()) }
    }

    #[inline(always)]
    unsafe fn store(v: float32x4_t) -> Pair {
        let mut p = [[0.0; 2]; 2];
        unsafe { vst1q_f32(p.as_mut_ptr().cast(), v) };
        p
    }

    #[inline(always)]
    unsafe fn step(sum: &mut float32x4_t, correction: &mut float32x4_t, v: float32x4_t) {
        unsafe {
            let next = vaddq_f32(*sum, v);
            let part = vsubq_f32(next, *sum);
            *correction = vaddq_f32(
                *correction,
                vaddq_f32(vsubq_f32(*sum, vsubq_f32(next, part)), vsubq_f32(v, part)),
            );
            *sum = next;
        }
    }

    #[inline(always)]
    pub fn push_run(
        state: &mut PushState,
        samples: &[f32],
        rotations: [&[[f32; 2]]; 2],
        endpoints: &mut [Pair],
        block: Option<(&mut Pair, &mut Pair)>,
    ) {
        assert_eq!(samples.len(), endpoints.len());
        assert!(rotations.iter().all(|r| r.len() == samples.len()));
        // SAFETY: all input slices have matching lengths; each output is initialized once.
        unsafe {
            let mut s = load(state.endpoint);
            let mut c = load(state.endpoint_correction);
            for i in 0..samples.len() {
                let r = vcombine_f32(
                    vld1_f32(rotations[0].as_ptr().add(i).cast()),
                    vld1_f32(rotations[1].as_ptr().add(i).cast()),
                );
                step(&mut s, &mut c, vmulq_f32(vdupq_n_f32(samples[i]), r));
                vst1q_f32(endpoints.as_mut_ptr().add(i).cast(), s);
            }
            state.endpoint = store(s);
            state.endpoint_correction = store(c);
            if let Some((prefix, correction)) = block {
                let mut ps = load(state.prefix);
                let mut pc = load(state.prefix_correction);
                step(&mut ps, &mut pc, s);
                pc = vaddq_f32(pc, c);
                state.prefix = store(ps);
                state.prefix_correction = store(pc);
                vst1q_f32(prefix.as_mut_ptr().cast(), ps);
                vst1q_f32(correction.as_mut_ptr().cast(), pc);
            }
        }
    }

    #[inline(always)]
    pub fn read_run(
        prefixes: [&Pair; 6],
        crosses: bool,
        a: &[Pair],
        b: &[Pair],
        first_zero: bool,
        sums: &mut [Pair],
        powers: &mut [[f32; 2]],
    ) {
        let n = powers.len();
        assert!(a.len() == n && b.len() == n && (sums.is_empty() || sums.len() == n));
        // SAFETY: Pair is contiguous; all slices cover the complete run.
        unsafe {
            let [l, r, lc, rc, boundary, bc] = prefixes;
            let mut s = vdupq_n_f32(0.0);
            let mut c = s;
            step(
                &mut s,
                &mut c,
                vsubq_f32(load(*if crosses { boundary } else { r }), load(*l)),
            );
            if crosses {
                step(&mut s, &mut c, load(*r));
            }
            let corrected = vaddq_f32(vaddq_f32(vsubq_f32(load(*bc), load(*lc)), load(*rc)), c);
            let middle = vaddq_f32(s, corrected);
            for i in 0..n {
                let (left, right) = if first_zero && i == 0 {
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0))
                } else {
                    (load(a[i]), load(b[i]))
                };
                let sum = vaddq_f32(vsubq_f32(middle, left), right);
                if !sums.is_empty() {
                    vst1q_f32(sums.as_mut_ptr().add(i).cast(), sum);
                }
                let squares = vmulq_f32(sum, sum);
                let p = vaddq_f32(squares, vrev64q_f32(squares));
                let pair = vuzp1_f32(vget_low_f32(p), vget_high_f32(p));
                vst1_f32(powers.as_mut_ptr().add(i).cast(), pair);
            }
        }
    }

    #[inline(always)]
    pub fn mix(sum: &mut Pair, correction: &mut Pair, sample: f32, rotations: Pair) {
        // SAFETY: AArch64 has NEON; Pair contains four contiguous initialized f32s.
        unsafe {
            let mut s = load(*sum);
            let mut c = load(*correction);
            step(
                &mut s,
                &mut c,
                vmulq_f32(vdupq_n_f32(sample), load(rotations)),
            );
            *sum = store(s);
            *correction = store(c);
        }
    }

    #[inline(always)]
    pub fn accumulate(sum: &mut Pair, correction: &mut Pair, value: Pair) {
        // SAFETY: same layout and target requirements as mix.
        unsafe {
            let mut s = load(*sum);
            let mut c = load(*correction);
            step(&mut s, &mut c, load(value));
            *sum = store(s);
            *correction = store(c);
        }
    }

    #[inline(always)]
    pub fn add(a: Pair, b: Pair) -> Pair {
        unsafe { store(vaddq_f32(load(a), load(b))) }
    }

    #[inline(always)]
    pub fn power(a: Pair) -> [f32; 2] {
        unsafe {
            let squares = vmulq_f32(load(a), load(a));
            let p = store(vaddq_f32(squares, vrev64q_f32(squares)));
            [p[0][0], p[1][0]]
        }
    }

    #[inline(always)]
    pub fn difference(
        l: Pair,
        r: Pair,
        lc: Pair,
        rc: Pair,
        boundary: Pair,
        bc: Pair,
        a: Pair,
        b: Pair,
        crosses: bool,
    ) -> Pair {
        unsafe {
            let mut s = vdupq_n_f32(0.0);
            let mut c = s;
            step(
                &mut s,
                &mut c,
                vsubq_f32(load(if crosses { boundary } else { r }), load(l)),
            );
            if crosses {
                step(&mut s, &mut c, load(r));
            }
            let corrected = vaddq_f32(vaddq_f32(vsubq_f32(load(bc), load(lc)), load(rc)), c);
            store(vaddq_f32(
                vsubq_f32(vaddq_f32(s, corrected), load(a)),
                load(b),
            ))
        }
    }
}

#[cfg(target_arch = "arm")]
mod imp {
    use super::{Pair, PushState};
    use core::arch::asm;

    macro_rules! step {
        () => {
            concat!(
                "vadd.f32 q3, q0, q2\n",
                "vsub.f32 q4, q3, q0\n",
                "vsub.f32 q5, q3, q4\n",
                "vsub.f32 q5, q0, q5\n",
                "vsub.f32 q4, q2, q4\n",
                "vadd.f32 q4, q5, q4\n",
                "vadd.f32 q1, q1, q4\n",
                "vmov q0, q3\n",
            )
        };
    }

    #[inline(always)]
    pub fn push_run(
        state: &mut PushState,
        samples: &[f32],
        rotations: [&[[f32; 2]]; 2],
        endpoints: &mut [Pair],
        block: Option<(&mut Pair, &mut Pair)>,
    ) {
        assert_eq!(samples.len(), endpoints.len());
        assert!(rotations.iter().all(|r| r.len() == samples.len()));
        if samples.is_empty() {
            return;
        }
        let (prefix, correction, complete) = match block {
            Some((p, c)) => (p as *mut Pair, c as *mut Pair, 1u32),
            None => (core::ptr::null_mut(), core::ptr::null_mut(), 0),
        };
        // SAFETY: runtime selection requires NEON; slices and optional outputs are validated.
        unsafe {
            asm!(
                ".fpu neon-vfpv4",
                "vld1.32 {{q0}}, [{state}]",
                "add {tmp}, {state}, #16", "vld1.32 {{q1}}, [{tmp}]",
                "2:",
                "vld1.32 {{d4}}, [{r0}]!", "vld1.32 {{d5}}, [{r1}]!",
                "vld1.32 {{d6[], d7[]}}, [{x}]!", "vmul.f32 q2, q2, q3",
                step!(),
                "vst1.32 {{q0}}, [{endpoints}]!",
                "subs {n}, {n}, #1", "bne 2b",
                "vst1.32 {{q0}}, [{state}]",
                "add {tmp}, {state}, #16", "vst1.32 {{q1}}, [{tmp}]",
                "cmp {complete}, #0", "beq 3f",
                "vmov q2, q0", "vmov q6, q1",
                "add {tmp}, {state}, #32", "vld1.32 {{q0}}, [{tmp}]",
                "add {tmp}, {state}, #48", "vld1.32 {{q1}}, [{tmp}]",
                step!(),
                "vadd.f32 q1, q1, q6",
                "add {tmp}, {state}, #32", "vst1.32 {{q0}}, [{tmp}]",
                "add {tmp}, {state}, #48", "vst1.32 {{q1}}, [{tmp}]",
                "vst1.32 {{q0}}, [{prefix}]", "vst1.32 {{q1}}, [{correction}]",
                "3:",
                state = in(reg) state,
                r0 = inout(reg) rotations[0].as_ptr() => _,
                r1 = inout(reg) rotations[1].as_ptr() => _,
                x = inout(reg) samples.as_ptr() => _,
                endpoints = inout(reg) endpoints.as_mut_ptr() => _,
                n = inout(reg) samples.len() => _,
                prefix = in(reg) prefix, correction = in(reg) correction,
                complete = in(reg) complete, tmp = out(reg) _,
                out("d0") _, out("d1") _, out("d2") _, out("d3") _,
                out("d4") _, out("d5") _, out("d6") _, out("d7") _,
                out("d8") _, out("d9") _, out("d10") _, out("d11") _,
                out("d12") _, out("d13") _, options(nostack),
            );
        }
    }

    #[inline(always)]
    pub fn read_run(
        prefixes: [&Pair; 6],
        crosses: bool,
        a: &[Pair],
        b: &[Pair],
        first_zero: bool,
        sums: &mut [Pair],
        powers: &mut [[f32; 2]],
    ) {
        let n = powers.len();
        assert!(a.len() == n && b.len() == n && (sums.is_empty() || sums.len() == n));
        if n == 0 {
            return;
        }
        macro_rules! run {
            ($store:literal) => {
                // SAFETY: prefixes are initialized and the slices cover all loop iterations.
                unsafe {
                    asm!(
                        ".fpu neon-vfpv4",
                        "veor q0, q0, q0", "veor q1, q1, q1",
                        "cmp {crosses}, #0", "ldreq {tmp}, [{p}, #4]", "ldrne {tmp}, [{p}, #16]",
                        "vld1.32 {{q2}}, [{tmp}]",
                        "ldr {tmp}, [{p}]", "vld1.32 {{q3}}, [{tmp}]", "vsub.f32 q2, q2, q3",
                        step!(),
                        "cmp {crosses}, #0", "beq 2f",
                        "ldr {tmp}, [{p}, #4]", "vld1.32 {{q2}}, [{tmp}]",
                        step!(),
                        "2:",
                        "ldr {tmp}, [{p}, #20]", "vld1.32 {{q2}}, [{tmp}]",
                        "ldr {tmp}, [{p}, #8]", "vld1.32 {{q3}}, [{tmp}]", "vsub.f32 q2, q2, q3",
                        "ldr {tmp}, [{p}, #12]", "vld1.32 {{q3}}, [{tmp}]", "vadd.f32 q2, q2, q3",
                        "vadd.f32 q2, q2, q1", "vadd.f32 q0, q0, q2",
                        "cmp {zero}, #0", "beq 3f",
                        "veor q1, q1, q1", "veor q2, q2, q2",
                        "add {a}, {a}, #16", "add {b}, {b}, #16", "b 4f",
                        "3:", "vld1.32 {{q1}}, [{a}]!", "vld1.32 {{q2}}, [{b}]!",
                        "4:", "vsub.f32 q3, q0, q1", "vadd.f32 q3, q3, q2",
                        $store,
                        "vmul.f32 q4, q3, q3", "vrev64.32 q5, q4", "vadd.f32 q4, q4, q5",
                        "vuzp.32 d8, d9", "vst1.32 {{d8}}, [{powers}]!",
                        "subs {n}, {n}, #1", "bne 3b",
                        p = in(reg) prefixes.as_ptr(), crosses = in(reg) u32::from(crosses),
                        zero = in(reg) u32::from(first_zero),
                        a = inout(reg) a.as_ptr() => _, b = inout(reg) b.as_ptr() => _,
                        sums = inout(reg) sums.as_mut_ptr() => _,
                        powers = inout(reg) powers.as_mut_ptr() => _, n = inout(reg) n => _,
                        tmp = out(reg) _,
                        out("d0") _, out("d1") _, out("d2") _, out("d3") _,
                        out("d4") _, out("d5") _, out("d6") _, out("d7") _,
                        out("d8") _, out("d9") _, out("d10") _, out("d11") _, options(nostack),
                    );
                }
            };
        }
        if sums.is_empty() {
            run!("/* {sums} */");
        } else {
            run!("vst1.32 {{q3}}, [{sums}]!");
        }
    }

    #[inline(always)]
    pub fn mix(sum: &mut Pair, correction: &mut Pair, sample: f32, rotations: Pair) {
        let samples = [sample; 4];
        // SAFETY: selection requires NEON; all loads/stores cover initialized Pair values.
        unsafe {
            asm!(
                ".fpu neon-vfpv4",
                "vld1.32 {{q0}}, [{s}]", "vld1.32 {{q1}}, [{c}]",
                "vld1.32 {{q2}}, [{x}]", "vld1.32 {{q3}}, [{r}]",
                "vmul.f32 q2, q2, q3",
                step!(),
                "vst1.32 {{q0}}, [{s}]", "vst1.32 {{q1}}, [{c}]",
                s = in(reg) sum.as_mut_ptr(), c = in(reg) correction.as_mut_ptr(),
                x = in(reg) samples.as_ptr(), r = in(reg) rotations.as_ptr(),
                out("d0") _, out("d1") _, out("d2") _, out("d3") _, out("d4") _, out("d5") _, out("d6") _, out("d7") _, out("d8") _, out("d9") _, out("d10") _, out("d11") _,
                options(nostack),
            );
        }
    }

    #[inline(always)]
    pub fn accumulate(sum: &mut Pair, correction: &mut Pair, value: Pair) {
        unsafe {
            asm!(
                ".fpu neon-vfpv4",
                "vld1.32 {{q0}}, [{s}]", "vld1.32 {{q1}}, [{c}]", "vld1.32 {{q2}}, [{v}]",
                step!(),
                "vst1.32 {{q0}}, [{s}]", "vst1.32 {{q1}}, [{c}]",
                s = in(reg) sum.as_mut_ptr(), c = in(reg) correction.as_mut_ptr(),
                v = in(reg) value.as_ptr(),
                out("d0") _, out("d1") _, out("d2") _, out("d3") _, out("d4") _, out("d5") _, out("d6") _, out("d7") _, out("d8") _, out("d9") _, out("d10") _, out("d11") _,
                options(nostack),
            );
        }
    }

    #[inline(always)]
    pub fn add(a: Pair, b: Pair) -> Pair {
        let mut result = [[0.0; 2]; 2];
        unsafe {
            asm!(
                ".fpu neon-vfpv4",
                "vld1.32 {{q0}}, [{a}]", "vld1.32 {{q1}}, [{b}]",
                "vadd.f32 q0, q0, q1", "vst1.32 {{q0}}, [{r}]",
                a = in(reg) a.as_ptr(), b = in(reg) b.as_ptr(), r = in(reg) result.as_mut_ptr(),
                out("d0") _, out("d1") _, out("d2") _, out("d3") _, options(nostack),
            );
        }
        result
    }

    #[inline(always)]
    pub fn power(a: Pair) -> [f32; 2] {
        let mut result = [[0.0; 2]; 2];
        unsafe {
            asm!(
                ".fpu neon-vfpv4",
                "vld1.32 {{q0}}, [{a}]", "vmul.f32 q0, q0, q0",
                "vrev64.32 q1, q0", "vadd.f32 q0, q0, q1", "vst1.32 {{q0}}, [{r}]",
                a = in(reg) a.as_ptr(), r = in(reg) result.as_mut_ptr(),
                out("d0") _, out("d1") _, out("d2") _, out("d3") _, options(nostack),
            );
        }
        [result[0][0], result[1][0]]
    }

    #[inline(always)]
    pub fn difference(
        l: Pair,
        r: Pair,
        lc: Pair,
        rc: Pair,
        boundary: Pair,
        bc: Pair,
        a: Pair,
        b: Pair,
        crosses: bool,
    ) -> Pair {
        let operands = [bc, lc, rc, a, b];
        let first = if crosses { boundary } else { r };
        let mut sum = [[0.0; 2]; 2];
        let mut correction = sum;
        let delta;
        unsafe {
            let mut d = sum;
            asm!(
                ".fpu neon-vfpv4",
                "vld1.32 {{q0}}, [{f}]", "vld1.32 {{q1}}, [{l}]",
                "vsub.f32 q0, q0, q1", "vst1.32 {{q0}}, [{d}]",
                f = in(reg) first.as_ptr(), l = in(reg) l.as_ptr(), d = in(reg) d.as_mut_ptr(),
                out("d0") _, out("d1") _, out("d2") _, out("d3") _, options(nostack),
            );
            delta = d;
        }
        accumulate(&mut sum, &mut correction, delta);
        if crosses {
            accumulate(&mut sum, &mut correction, r);
        }
        unsafe {
            asm!(
                ".fpu neon-vfpv4",
                "vld1.32 {{q0}}, [{s}]", "vld1.32 {{q1}}, [{c}]",
                "add {tmp}, {p}, #0", "vld1.32 {{q2}}, [{tmp}]",
                "add {tmp}, {p}, #16", "vld1.32 {{q3}}, [{tmp}]", "vsub.f32 q2, q2, q3",
                "add {tmp}, {p}, #32", "vld1.32 {{q3}}, [{tmp}]", "vadd.f32 q2, q2, q3",
                "vadd.f32 q2, q2, q1", "vadd.f32 q0, q0, q2",
                "add {tmp}, {p}, #48", "vld1.32 {{q3}}, [{tmp}]", "vsub.f32 q0, q0, q3",
                "add {tmp}, {p}, #64", "vld1.32 {{q3}}, [{tmp}]", "vadd.f32 q0, q0, q3",
                "vst1.32 {{q0}}, [{s}]",
                s = in(reg) sum.as_mut_ptr(), c = in(reg) correction.as_ptr(),
                p = in(reg) operands.as_ptr(), tmp = out(reg) _,
                out("d0") _, out("d1") _, out("d2") _, out("d3") _, out("d4") _, out("d5") _, out("d6") _, out("d7") _, options(nostack),
            );
        }
        sum
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
mod imp {
    use super::{Pair, PushState};
    #[inline(always)]
    pub fn push_run(
        _: &mut PushState,
        _: &[f32],
        _: [&[[f32; 2]]; 2],
        _: &mut [Pair],
        _: Option<(&mut Pair, &mut Pair)>,
    ) {
        unreachable!("NEON unavailable")
    }
    #[inline(always)]
    pub fn read_run(
        _: [&Pair; 6],
        _: bool,
        _: &[Pair],
        _: &[Pair],
        _: bool,
        _: &mut [Pair],
        _: &mut [[f32; 2]],
    ) {
        unreachable!("NEON unavailable")
    }
    pub fn mix(_: &mut Pair, _: &mut Pair, _: f32, _: Pair) {
        unreachable!("NEON unavailable")
    }
    pub fn accumulate(_: &mut Pair, _: &mut Pair, _: Pair) {
        unreachable!("NEON unavailable")
    }
    pub fn add(_: Pair, _: Pair) -> Pair {
        unreachable!("NEON unavailable")
    }
    pub fn power(_: Pair) -> [f32; 2] {
        unreachable!("NEON unavailable")
    }
    pub fn difference(
        _: Pair,
        _: Pair,
        _: Pair,
        _: Pair,
        _: Pair,
        _: Pair,
        _: Pair,
        _: Pair,
        _: bool,
    ) -> Pair {
        unreachable!("NEON unavailable")
    }
}

pub use imp::{accumulate, add, difference, mix, power, push_run, read_run};

#[cfg(test)]
mod tests {
    use super::*;

    fn flush(x: f32) -> f32 {
        if cfg!(target_arch = "arm") && x.is_subnormal() {
            0.0f32.copysign(x)
        } else {
            x
        }
    }

    fn round(x: f64) -> f32 {
        if cfg!(target_arch = "arm") && x != 0.0 && x.abs() < f32::MIN_POSITIVE as f64 {
            0.0f32.copysign(x as f32)
        } else {
            x as f32
        }
    }
    fn add(a: f32, b: f32) -> f32 {
        round(flush(a) as f64 + flush(b) as f64)
    }
    fn sub(a: f32, b: f32) -> f32 {
        round(flush(a) as f64 - flush(b) as f64)
    }
    fn mul(a: f32, b: f32) -> f32 {
        round(flush(a) as f64 * flush(b) as f64)
    }
    fn step(s: &mut f32, c: &mut f32, v: f32) {
        let next = add(*s, v);
        let part = sub(next, *s);
        *c = add(*c, add(sub(*s, sub(next, part)), sub(v, part)));
        *s = next;
    }
    fn bits(p: Pair) -> [[u32; 2]; 2] {
        p.map(|v| v.map(f32::to_bits))
    }

    #[test]
    fn primitives_match_declared_underflow_and_order() {
        if !available() {
            return;
        }
        check_environment().unwrap();
        let mut seed = 8102u32;
        for _ in 0..2000 {
            let mut next = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = f32::from_bits(seed);
                if x.is_finite() {
                    x.clamp(-1e10, 1e10)
                } else {
                    -0.0
                }
            };
            let p: [Pair; 8] = std::array::from_fn(|_| std::array::from_fn(|_| [next(), next()]));
            let sample = next();
            let (mut s, mut c) = (p[0], p[1]);
            mix(&mut s, &mut c, sample, p[2]);
            let (mut es, mut ec) = (p[0], p[1]);
            for t in 0..2 {
                for k in 0..2 {
                    step(&mut es[t][k], &mut ec[t][k], mul(sample, p[2][t][k]));
                }
            }
            assert_eq!(bits(s), bits(es));
            assert_eq!(bits(c), bits(ec));
            super::accumulate(&mut s, &mut c, p[3]);
            for t in 0..2 {
                for k in 0..2 {
                    step(&mut es[t][k], &mut ec[t][k], p[3][t][k]);
                }
            }
            assert_eq!(bits(s), bits(es));
            assert_eq!(bits(c), bits(ec));
            assert_eq!(
                bits(super::add(p[0], p[1])),
                bits(std::array::from_fn(|t| std::array::from_fn(|k| add(
                    p[0][t][k], p[1][t][k]
                ))))
            );
            assert_eq!(
                power(p[0]).map(f32::to_bits),
                p[0].map(|[re, im]| add(mul(re, re), mul(im, im)))
                    .map(f32::to_bits)
            );
            for crosses in [false, true] {
                let actual = difference(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], crosses);
                let expected = std::array::from_fn(|t| {
                    std::array::from_fn(|k| {
                        let (mut s, mut c) = (0.0, 0.0);
                        step(
                            &mut s,
                            &mut c,
                            sub(p[if crosses { 4 } else { 1 }][t][k], p[0][t][k]),
                        );
                        if crosses {
                            step(&mut s, &mut c, p[1][t][k]);
                        }
                        s = add(s, add(add(sub(p[5][t][k], p[2][t][k]), p[3][t][k]), c));
                        add(sub(s, p[6][t][k]), p[7][t][k])
                    })
                });
                assert_eq!(bits(actual), bits(expected));
            }
        }
    }

    #[test]
    fn multiplication_is_not_fused() {
        if !available() {
            return;
        }
        let sample = 1.0 + f32::EPSILON;
        let rotation = 1.0 - f32::EPSILON;
        assert_ne!(sample.mul_add(rotation, -1.0), 0.0);
        let mut s = [[-1.0; 2]; 2];
        let mut c = [[0.0; 2]; 2];
        mix(&mut s, &mut c, sample, [[rotation; 2]; 2]);
        assert_eq!(bits(s), [[0; 2]; 2]);
        assert_eq!(bits(c), [[0; 2]; 2]);
    }

    #[test]
    fn tininess_before_rounding_and_signed_zero() {
        if !available() {
            return;
        }
        let rotation = f32::from_bits(0x3f7fffff);
        let tiny = f32::MIN_POSITIVE;
        assert_eq!(tiny * rotation, tiny);
        let mut sum = [[0.0, -0.0]; 2];
        let mut correction = [[0.0; 2]; 2];
        mix(&mut sum, &mut correction, tiny, [[rotation, -rotation]; 2]);
        let expected = if cfg!(target_arch = "arm") { 0.0 } else { tiny };
        assert_eq!(bits(sum), bits([[expected, -expected]; 2]));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fpcr_is_checked_without_mutating_bank_or_environment() {
        use super::super::{coordinates::Frequency, p1_tones::ToneBank};
        struct Restore(u64);
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe {
                    core::arch::asm!("msr fpcr, {c}", c = in(reg) self.0, options(nomem, nostack));
                }
            }
        }
        let original: u64;
        unsafe {
            core::arch::asm!("mrs {c}, fpcr", c = out(reg) original, options(nomem, nostack));
        }
        let f = Frequency::new(0, 1).unwrap();
        let mut bank = ToneBank::new(0, 480, [f; 2]).unwrap();
        for control in [original | (1 << 24), original | (1 << 22)] {
            let restore = Restore(original);
            unsafe {
                core::arch::asm!("msr fpcr, {c}", c = in(reg) control, options(nomem, nostack));
            }
            assert!(bank.push(0, &[0.0]).is_err());
            assert!(bank.read(0, 480, 240, true).is_err());
            let observed: u64;
            unsafe {
                core::arch::asm!("mrs {c}, fpcr", c = out(reg) observed, options(nomem, nostack));
            }
            assert_eq!(control, observed);
            assert_eq!(bank.len(), 0);
            drop(restore);
        }
        check_environment().unwrap();
    }
}

pub fn check_hann_environment() -> Result<(), &'static str> {
    #[cfg(target_arch = "aarch64")]
    {
        let control: u64;
        // SAFETY: reading FPCR does not change the floating point environment.
        unsafe {
            core::arch::asm!("mrs {c}, fpcr", c = out(reg) control, options(nomem, nostack));
        }
        if control & ((3 << 22) | (1 << 24) | 3) != 0 {
            return Err("Hann arithmetic requires FPCR round-to-nearest and gradual underflow");
        }
    }
    #[cfg(target_arch = "arm")]
    {
        let control: u32;
        // SAFETY: the hard-float ARMv7 target provides VFP FPSCR.
        unsafe {
            core::arch::asm!("vmrs {c}, fpscr", c = out(reg) control, options(nomem, nostack));
        }
        if control & ((3 << 22) | (1 << 24)) != 0 {
            return Err(
                "Hann arithmetic requires FPSCR round-to-nearest and gradual VFP underflow",
            );
        }
    }
    Ok(())
}

macro_rules! scalar_op {
    ($name:ident, $op:tt, $instruction:literal) => {
        #[inline(always)]
        pub fn $name(a: f32, b: f32) -> f32 {
            #[cfg(target_arch = "arm")]
            {
                let result;
                // SAFETY: hard-float ARMv7 provides VFP; sreg forces gradual scalar arithmetic.
                unsafe {
                    core::arch::asm!($instruction, r = lateout(sreg) result,
                        a = in(sreg) a, b = in(sreg) b, options(pure, nomem, nostack));
                }
                result
            }
            #[cfg(not(target_arch = "arm"))]
            { a $op b }
        }
    };
}
scalar_op!(scalar_add, +, "vadd.f32 {r}, {a}, {b}");
scalar_op!(scalar_sub, -, "vsub.f32 {r}, {a}, {b}");
scalar_op!(scalar_mul, *, "vmul.f32 {r}, {a}, {b}");

#[cfg(test)]
mod hann_tests {
    use super::super::p1_hann::HannBank;
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn invalid_fpcr_rejects_without_mutation() {
        struct Restore(u64);
        impl Drop for Restore {
            fn drop(&mut self) {
                // SAFETY: restore this test thread's original FPCR.
                unsafe {
                    core::arch::asm!("msr fpcr, {c}", c = in(reg) self.0, options(nomem, nostack));
                }
            }
        }
        let original: u64;
        // SAFETY: reading FPCR does not modify it.
        unsafe {
            core::arch::asm!("mrs {c}, fpcr", c = out(reg) original, options(nomem, nostack));
        }
        let mut bank = HannBank::new(0, 6000, 1).unwrap();
        for control in [original | (1 << 24), original | (1 << 22)] {
            let restore = Restore(original);
            // SAFETY: only this test thread is affected; the guard restores FPCR.
            unsafe {
                core::arch::asm!("msr fpcr, {c}", c = in(reg) control, options(nomem, nostack));
            }
            assert!(HannBank::new(0, 6000, 1).is_err());
            assert!(bank.push(0, &[1.0]).is_err());
            assert!(bank.profile(0, 6000, true).is_err());
            assert!(bank.test_empty().0);
            assert!(bank.test_empty().1);
            let observed: u64;
            // SAFETY: reading FPCR does not modify it.
            unsafe {
                core::arch::asm!("mrs {c}, fpcr", c = out(reg) observed, options(nomem, nostack));
            }
            assert_eq!(observed, control);
            drop(restore);
        }
    }
}
