// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

#[derive(Clone, Copy)]
pub enum Magnitude {
    Hypot,
    Fused,
    Plain,
}
impl Magnitude {
    fn apply(self, re: f64, im: f64) -> f64 {
        match self {
            Self::Hypot => re.hypot(im),
            Self::Fused | Self::Plain => {
                let large = re.abs().max(im.abs());
                let small = re.abs().min(im.abs());
                let r = if large == 0.0 { 0.0 } else { small / large };
                let square = match self {
                    Self::Fused => r.mul_add(r, 1.0),
                    _ => r * r + 1.0,
                };
                large * square.sqrt()
            }
        }
    }
}

pub fn sliding(
    audio: &[f64],
    n: usize,
    oscillator: &[[f64; 2]],
    out: &mut [f64],
    mode: Magnitude,
) -> bool {
    let mut prefix = vec![[0.0, 0.0]; n];
    let mut acc = [0.0, 0.0];
    let mut phase = 0;
    let mut slot = 0;
    for (i, &x) in audio.iter().enumerate() {
        let [c, d] = oscillator[phase];
        phase += 1;
        if phase == oscillator.len() {
            phase = 0;
        }
        let re = x * c - 0.0 * d;
        let im = x * d + 0.0 * c;
        if i == 0 {
            acc = [re, im];
        } else {
            acc[0] += re;
            acc[1] += im;
        }
        if !re.is_finite() || !im.is_finite() || !acc[0].is_finite() || !acc[1].is_finite() {
            return false;
        }
        slot += 1;
        if slot == n {
            slot = 0;
        }
        if i + 1 >= n {
            let re = acc[0] - prefix[slot][0];
            let im = acc[1] - prefix[slot][1];
            let magnitude = mode.apply(re, im);
            if !re.is_finite() || !im.is_finite() || !magnitude.is_finite() {
                return false;
            }
            out[i + 1 - n] = magnitude;
        }
        prefix[slot] = acc;
    }
    true
}

fn pairwise(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        let mut result = -0.0;
        for &v in values {
            result += v;
        }
        result
    } else if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&values[..8]);
        let end = n - n % 8;
        for block in values[8..end].chunks_exact(8) {
            for j in 0..8 {
                r[j] += block[j];
            }
        }
        let mut result = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &values[end..] {
            result += v;
        }
        result
    } else {
        let half = (n / 2) & !7;
        pairwise(&values[..half]) + pairwise(&values[half..])
    }
}

pub fn position(
    mark: &[f64],
    space: &[f64],
    env: &[f64],
    starts: &[i64],
    sps: usize,
    nbits: usize,
    tail: usize,
) -> (bool, usize) {
    let mut eye = vec![0.0; nbits];
    let mut tails = vec![0.0; tail];
    let mut best = 0;
    let mut maximum = f64::NEG_INFINITY;
    for (i, &start) in starts.iter().enumerate() {
        for (j, value) in eye.iter_mut().enumerate() {
            let p = start as usize + j * sps;
            *value = (mark[p] - space[p]).abs();
        }
        for (j, value) in tails.iter_mut().enumerate() {
            *value = env[start as usize + (nbits + j) * sps];
        }
        let score = (0.0 + pairwise(&eye)) - (0.0 + pairwise(&tails));
        if !score.is_finite() {
            return (false, 0);
        }
        if score > maximum {
            maximum = score;
            best = i;
        }
    }
    (true, best)
}

pub fn gather_frames(
    mark: &[f64],
    space: &[f64],
    starts: &[i64],
    sps: usize,
    nbytes: usize,
    skips: &[usize],
    frames: &mut [u8],
    ok: &mut [u8],
    polynomial: u16,
    init: u16,
    xorout: u16,
    reflected: bool,
) -> bool {
    if !mark.iter().chain(space).all(|x| x.is_finite()) {
        return false;
    }
    let k = starts.len();
    let mut table = [0u16; 256];
    for (byte, slot) in table.iter_mut().enumerate() {
        let mut reg = if reflected {
            byte as u16
        } else {
            (byte as u16) << 8
        };
        for _ in 0..8 {
            reg = if reflected {
                (reg >> 1) ^ if reg & 1 != 0 { polynomial } else { 0 }
            } else {
                (reg << 1) ^ if reg & 0x8000 != 0 { polynomial } else { 0 }
            };
        }
        *slot = reg;
    }
    for (i, (&start, row)) in starts.iter().zip(frames.chunks_mut(nbytes)).enumerate() {
        for (b, byte) in row.iter_mut().enumerate() {
            *byte = 0;
            for bit in 0..8 {
                let j = start as usize + (b * 8 + bit) * sps;
                *byte |= u8::from(mark[j] > space[j]) << bit;
            }
        }
        for (s, &skip) in skips.iter().enumerate() {
            for polarity in 0..2 {
                let mask = if polarity == 0 { 0 } else { 0xff };
                let mut reg = if reflected { init.reverse_bits() } else { init };
                for &byte in &row[skip..nbytes - 2] {
                    let byte = byte ^ mask;
                    reg = if reflected {
                        (reg >> 8) ^ table[((reg ^ byte as u16) & 0xff) as usize]
                    } else {
                        (reg << 8) ^ table[((reg >> 8) ^ byte as u16) as usize]
                    };
                }
                reg ^= xorout;
                let trailer = u16::from_le_bytes([row[nbytes - 2] ^ mask, row[nbytes - 1] ^ mask]);
                ok[(s * 2 + polarity) * k + i] = u8::from(reg == trailer);
            }
        }
    }
    true
}

pub fn slice_eyes(
    audio: &[f64],
    bounds: &[i64],
    n: usize,
    oscillators: &[&[[f64; 2]]],
    nbits: usize,
    tail: usize,
    bits: &mut [u8],
    mode: Magnitude,
) -> bool {
    let pad = tail * n;
    let minimum = nbits * n;
    if !audio.iter().all(|x| x.is_finite())
        || !oscillators
            .iter()
            .all(|x| x.iter().all(|z| z[0].is_finite() && z[1].is_finite()))
    {
        return false;
    }
    for (pair, row) in bounds.chunks_exact(2).zip(bits.chunks_mut(nbits)) {
        let slice = &audio[pair[0] as usize..pair[1] as usize];
        let mut padded = Vec::with_capacity(slice.len() + pad);
        padded.extend_from_slice(slice);
        padded.resize(slice.len() + pad, 0.0);
        let len = padded.len() - n + 1;
        let mut mark = vec![0.0; len];
        let mut space = vec![0.0; len];
        if !sliding(&padded, n, oscillators[0], &mut mark, mode)
            || !sliding(&padded, n, oscillators[1], &mut space, mode)
        {
            return false;
        }
        let env: Vec<_> = mark.iter().zip(&space).map(|(m, s)| m + s).collect();
        if !env.iter().all(|x| x.is_finite()) {
            return false;
        }
        let starts: Vec<_> = (0..slice.len() - minimum + 1).map(|x| x as i64).collect();
        let (finite, best) = position(&mark, &space, &env, &starts, n, nbits, tail);
        if !finite {
            return false;
        }
        for (j, bit) in row.iter_mut().enumerate() {
            *bit = u8::from(mark[best + j * n] > space[best + j * n]);
        }
    }
    true
}

pub fn sliding_magnitudes(
    audio: &[f64],
    n: usize,
    oscillators: &[&[[f64; 2]]],
    out: &mut [f64],
    mode: Magnitude,
) -> bool {
    if !audio.iter().all(|x| x.is_finite()) {
        return false;
    }
    let width = audio.len() - n + 1;
    for (oscillator, row) in oscillators.iter().zip(out.chunks_mut(width)) {
        if !oscillator
            .iter()
            .all(|z| z[0].is_finite() && z[1].is_finite())
            || !sliding(audio, n, oscillator, row, mode)
        {
            return false;
        }
    }
    true
}

pub fn eye_argmax(
    mark: &[f64],
    space: &[f64],
    env: &[f64],
    starts: &[i64],
    sps: usize,
    nbits: usize,
    tail: usize,
) -> (bool, usize) {
    if !mark.iter().chain(space).chain(env).all(|x| x.is_finite()) {
        return (false, 0);
    }
    position(mark, space, env, starts, sps, nbits, tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_hand_checked_and_nonfinite() {
        for mode in [Magnitude::Hypot, Magnitude::Fused, Magnitude::Plain] {
            let mut out = [0.0; 2];
            assert!(sliding_magnitudes(
                &[1.0, 2.0, 3.0],
                2,
                &[&[[1.0, 0.0]]],
                &mut out,
                mode
            ));
            assert_eq!(out, [3.0, 5.0]);
            assert!(!sliding_magnitudes(
                &[f64::NAN],
                1,
                &[&[[1.0, 0.0]]],
                &mut out[..1],
                mode
            ));
        }
    }

    #[test]
    fn gather_lsb_and_crc_polarities() {
        let mark = [1.0; 16];
        let mut frames = [0; 2];
        let mut ok = [0; 2];
        assert!(gather_frames(
            &mark,
            &[0.0; 16],
            &[0],
            1,
            2,
            &[0],
            &mut frames,
            &mut ok,
            0x1021,
            0xffff,
            0,
            false
        ));
        assert_eq!(frames, [0xff, 0xff]);
        assert_eq!(ok, [1, 0]);
    }

    #[test]
    fn eye_first_tie_and_tail_penalty() {
        assert_eq!(
            eye_argmax(&[2.0, 2.0, 1.0], &[0.0; 3], &[0.0; 3], &[0, 1], 1, 1, 0),
            (true, 0)
        );
        assert_eq!(
            eye_argmax(
                &[2.0, 2.0, 1.0],
                &[0.0; 3],
                &[0.0, 3.0, 0.0],
                &[0, 1],
                1,
                1,
                1
            ),
            (true, 1)
        );
        assert_eq!(pairwise(&[-0.0]).to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn slice_hand_checked_ties() {
        let mut bits = [9; 2];
        assert!(slice_eyes(
            &[1.0, 0.0],
            &[0, 2],
            1,
            &[&[[1.0, 0.0]], &[[0.0, 0.0]]],
            2,
            0,
            &mut bits,
            Magnitude::Plain
        ));
        assert_eq!(bits, [1, 0]);
    }
}
