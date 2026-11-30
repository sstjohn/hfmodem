// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

const fn table(reflected: bool) -> [u16; 256] {
    let mut out = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut reg = if reflected {
            byte as u16
        } else {
            (byte as u16) << 8
        };
        let mut bit = 0;
        while bit < 8 {
            reg = if reflected {
                (reg >> 1) ^ if reg & 1 != 0 { 0x8408 } else { 0 }
            } else {
                (reg << 1) ^ if reg & 0x8000 != 0 { 0x1021 } else { 0 }
            };
            bit += 1;
        }
        out[byte] = reg;
        byte += 1;
    }
    out
}

const LSB: [u16; 256] = table(true);
const MSB: [u16; 256] = table(false);

#[derive(Clone, Copy)]
pub enum Variant {
    X25,
    Kermit,
    CcittFalse,
}

impl Variant {
    pub fn from_name(name: &str) -> Result<Self, &'static str> {
        match name {
            "x25" => Ok(Self::X25),
            "kermit" => Ok(Self::Kermit),
            "ccitt-false" => Ok(Self::CcittFalse),
            _ => Err("unknown CRC variant"),
        }
    }

    pub fn checksum(self, bytes: &[u8], invert: bool) -> u16 {
        let mut reg = if matches!(self, Self::Kermit) {
            0
        } else {
            0xffff
        };
        let mask = if invert { 0xff } else { 0 };
        for &byte in bytes {
            let byte = (byte ^ mask) as u16;
            reg = if matches!(self, Self::CcittFalse) {
                (reg << 8) ^ MSB[((reg >> 8) ^ byte) as usize]
            } else {
                (reg >> 8) ^ LSB[((reg ^ byte) & 0xff) as usize]
            };
        }
        reg ^ if matches!(self, Self::X25) { 0xffff } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_vectors_and_complement() {
        for (variant, check, empty) in [
            (Variant::X25, 0x906e, 0),
            (Variant::Kermit, 0x2189, 0),
            (Variant::CcittFalse, 0x29b1, 0xffff),
        ] {
            assert_eq!(variant.checksum(b"123456789", false), check);
            assert_eq!(variant.checksum(&[], false), empty);
            let inverted: Vec<_> = b"123456789".iter().map(|b| !b).collect();
            assert_eq!(variant.checksum(&inverted, true), check);
        }
        assert_eq!(&LSB[..3], &[0, 0x1189, 0x2312]);
        assert!(Variant::from_name("unknown").is_err());
    }
}

impl Variant {
    pub fn rows(self, data: &[u8], rows: usize, cols: usize) -> Vec<u16> {
        (0..rows)
            .map(|i| self.checksum(&data[i * cols..(i + 1) * cols], false))
            .collect()
    }
}
