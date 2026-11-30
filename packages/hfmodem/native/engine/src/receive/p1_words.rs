// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

pub const BITS: usize = 12;
pub const WORDS: [u16; 6] = [0x4d5, 0xab2, 0x34b, 0xd2c, 0x6a9, 0x59a];

pub fn nearest(bits: &[u8; BITS], msb_first: bool) -> (usize, u32, u8) {
    let mut window = 0u16;
    for j in 0..BITS {
        window = (window << 1) | bits[if msb_first { j } else { BITS - 1 - j }] as u16;
    }
    let mut best = (0, u32::MAX, 0);
    for sense in 0..2 {
        let read = window ^ if sense == 0 { 0 } else { 0xfff };
        for (index, word) in WORDS.iter().enumerate() {
            let errors = (read ^ word).count_ones();
            if errors < best.1 {
                best = (index, errors, sense);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_senses_and_ordered_ties() {
        for (index, word) in WORDS.iter().enumerate() {
            for sense in 0..2 {
                let bits = std::array::from_fn(|j| ((word >> j) as u8 & 1) ^ sense);
                assert_eq!(nearest(&bits, false), (index, 0, sense));
            }
        }
        assert_eq!(nearest(&[0; BITS], false), (0, 6, 0));
    }
}
