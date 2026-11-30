// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: i64,
    pub end: i64,
}

impl Span {
    pub fn new(start: i64, length: usize) -> Result<Self, &'static str> {
        let end = start
            .checked_add(i64::try_from(length).map_err(|_| "sample length overflow")?)
            .ok_or("absolute support overflow")?;
        Ok(Self { start, end })
    }

    pub fn padding(self, available: Self) -> (usize, usize) {
        let before = (available.start as i128 - self.start as i128)
            .clamp(0, self.end as i128 - self.start as i128) as usize;
        let after = (self.end as i128 - available.end as i128)
            .clamp(0, self.end as i128 - self.start as i128) as usize;
        (before, after)
    }
}

/// Reduced, so equal frequencies compare equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frequency {
    numerator: i128,
    denominator: i128,
}

impl Frequency {
    pub fn new(numerator: i64, denominator: u64) -> Result<Self, &'static str> {
        if denominator == 0 || numerator < 0 || numerator as i128 > 24000 * denominator as i128 {
            return Err("frequency must be rational Hz in [0, 24000]");
        }
        let mut a = numerator as i128;
        let mut b = 48000 * denominator as i128;
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Ok(Self {
            numerator: numerator as i128 / a,
            denominator: 48000 * denominator as i128 / a,
        })
    }

    pub fn period(self) -> Option<usize> {
        (self.denominator <= 48000).then_some(self.denominator as usize)
    }

    pub fn oscillator(self, sample: i64) -> [f32; 2] {
        let phase = (sample as i128 * self.numerator).rem_euclid(self.denominator);
        let angle = -std::f64::consts::TAU * (phase as f64 / self.denominator as f64);
        let (sin, cos) = super::sincos::sin_cos(angle);
        [cos as f32, sin as f32]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational_absolute_phase() {
        let a = Frequency::new(11201, 8).unwrap();
        let b = Frequency::new(22402, 16).unwrap();
        for sample in [i64::MIN, -4097, -1, 0, 1, 4096, i64::MAX] {
            assert_eq!(a.oscillator(sample), b.oscillator(sample));
        }
        assert_eq!(Frequency::new(1400, 1).unwrap().period(), Some(240));
        assert!(Frequency::new(1, 0).is_err());
        assert!(Span::new(i64::MAX, 1).is_err());
        assert_eq!(
            Span::new(-10, 30)
                .unwrap()
                .padding(Span::new(0, 10).unwrap()),
            (10, 10)
        );
    }
}
