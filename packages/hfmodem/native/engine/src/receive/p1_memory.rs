// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use arrayvec::ArrayVec;

use super::crc::Variant;
use super::p1_tones::{Arithmetic, MarkSpace, Readout, StreamPair};
use super::work::{Lease, lease};

pub const SLIP: usize = 8;
/// Copies a lane holds; one more stands while the oldest is evicted.
pub const COPIES: usize = 4;

/// Leased, so memory carried through a read's frame stays small.
pub type Values = Lease<f64>;
pub type Row = ArrayVec<u8, { 192 / 8 }>;

pub fn nbits(baud: usize) -> Result<usize, &'static str> {
    match baud {
        100 => Ok(96),
        200 => Ok(192),
        _ => Err("expected 100 or 200 baud"),
    }
}

#[derive(Clone, Default)]
#[cfg_attr(test, derive(PartialEq))]
pub struct Softs {
    pub baud: usize,
    pub onsets: Lease<usize>,
    pub starts: Lease<usize>,
    pub scores: Lease<f64>,
    pub best: Option<usize>,
    pub values: Values,
}

pub fn packet_softs(
    samples: &[f32],
    baud: usize,
    arithmetic: Arithmetic,
) -> Result<Softs, &'static str> {
    super::work::complete(packet_softs_work(
        samples,
        baud,
        &mut MarkSpace::request(arithmetic),
    ))
}

pub async fn packet_softs_work(
    samples: &[f32],
    baud: usize,
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> Result<Softs, &'static str> {
    let bits = nbits(baud)?;
    let sps = 48000 / baud;
    let mut out = Softs {
        baud,
        ..Softs::default()
    };
    if samples.len() < bits * sps {
        return Ok(out);
    }
    let pad = SLIP * sps;
    let x = super::work::collect(
        std::iter::repeat_n(0.0, pad)
            .chain(samples.iter().copied())
            .chain(std::iter::repeat_n(0.0, pad + 2 * sps)),
    )
    .await;
    // The pad is zeros around the samples, which start at the kernel's 0.
    let tones = marks
        .bank_work(0, &x, -(pad as i64), pad..pad + samples.len())
        .await?
        .read_work(0, x.len(), sps, false, Readout::Magnitudes)
        .await?;
    let env = |i: usize| {
        let [m, s] = tones.magnitudes[i];
        m as f64 + s as f64
    };
    let d = |i: usize| {
        let [m, s] = tones.magnitudes[i];
        m as f64 - s as f64
    };
    let mut maximum = 0.0f64;
    for lo in (0..tones.magnitudes.len()).step_by(256) {
        for i in lo..(lo + 256).min(tones.magnitudes.len()) {
            maximum = maximum.max(env(i));
        }
        super::work::checkpoint().await;
    }
    let mut hot = false;
    let mut count = 0;
    for i in 0..tones.magnitudes.len() {
        let next = env(i) > 0.3 * maximum;
        count += usize::from(next && !hot);
        hot = next;
        if i % 128 == 127 {
            super::work::checkpoint().await;
        }
    }
    super::p1_live_memory::trace_limit(count, 4096)?;
    out.onsets = lease(count);
    out.starts = lease(count * 17);
    hot = false;
    for i in 0..tones.magnitudes.len() {
        let next = env(i) > 0.3 * maximum;
        if next && !hot {
            out.onsets.push(i);
            let lo = pad.max(i.saturating_sub(sps));
            out.starts.extend((lo..=lo + 2 * sps).step_by(sps / 8));
        }
        hot = next;
        if i % 256 == 255 {
            super::work::checkpoint().await;
        }
    }
    super::work::sort(&mut out.starts, usize::cmp).await;
    let mut used = 0;
    for i in 0..out.starts.len() {
        let v = out.starts[i];
        if (used == 0 || out.starts[used - 1] != v)
            && v + (bits + 1) * sps < tones.magnitudes.len() - pad
        {
            out.starts[used] = v;
            used += 1;
        }
        if i % 128 == 127 {
            super::work::checkpoint().await;
        }
    }
    out.starts.truncate(used);
    out.scores = lease(used);
    for &start in &out.starts {
        super::work::checkpoint().await;
        out.scores.push(
            (0..bits).map(|b| d(start + b * sps).abs()).sum::<f64>()
                - env(start + bits * sps)
                - env(start + (bits + 1) * sps),
        );
    }
    let mut winner = None;
    for (i, &score) in out.scores.iter().enumerate() {
        if i % 128 == 127 {
            super::work::checkpoint().await;
        }
        if winner.is_none_or(|j: usize| score > out.scores[j]) {
            winner = Some(i);
        }
    }
    if let Some(i) = winner {
        let best = out.starts[i];
        out.best = Some(best);
        let values: Values = (0..bits + 2 * SLIP)
            .map(|b| d(best - pad + b * sps))
            .collect();
        let scale = values[SLIP..SLIP + bits]
            .iter()
            .map(|v| v.abs())
            .sum::<f64>()
            / bits as f64;
        if scale > 0.0 {
            out.values = values.iter().map(|v| v / scale).collect();
        }
    }
    Ok(out)
}

pub fn slid(d: &[f64], shift: i32) -> Values {
    (0..d.len())
        .map(|i| {
            let j = i as i32 - shift;
            if j >= 0 && (j as usize) < d.len() {
                d[j as usize]
            } else {
                0.0
            }
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Copy {
    pub id: u64,
    pub shift: i32,
    pub flipped: bool,
    pub values: Values,
}

#[derive(Debug, Default, PartialEq)]
pub struct Lane {
    pub copies: Lease<Copy>,
    pub flipped: bool,
}

impl Clone for Lane {
    /// With room for the copy an addition pushes before it evicts, so a
    /// proposal's lane never grows.
    fn clone(&self) -> Self {
        let mut copies = lease(COPIES + 1);
        copies.extend(self.copies.iter().cloned());
        Self {
            copies,
            flipped: self.flipped,
        }
    }
}

impl Lane {
    pub fn sum(&self) -> Values {
        let n = self.copies.first().map_or(0, |c| c.values.len());
        let mut sum: Values = std::iter::repeat_n(0.0, n).collect();
        for copy in &self.copies {
            for (s, &v) in sum.iter_mut().zip(&copy.values) {
                *s += v;
            }
        }
        sum
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Memory {
    pub lanes: [Lane; 2],
    pub next_copy: u64,
}

#[cfg_attr(test, derive(PartialEq))]
pub struct Combined {
    pub row: Row,
    pub baud: usize,
    pub origin: usize,
    pub invert: bool,
}

#[cfg_attr(test, derive(PartialEq))]
pub struct Trial {
    pub origin: usize,
    pub invert: bool,
    pub row: Row,
    pub crc: Option<(u16, u16)>,
}

#[cfg_attr(test, derive(PartialEq))]
pub struct Addition {
    pub baud: usize,
    pub copy: Copy,
    pub correlations: ArrayVec<f64, { 2 * SLIP + 1 }>,
    pub evicted: Option<u64>,
    pub lane: Lane,
    pub trials: Lease<Trial>,
    pub selected: Option<Combined>,
}

impl Memory {
    pub fn clear(&mut self) {
        self.lanes = std::array::from_fn(|_| Lane::default());
    }

    pub fn add(&mut self, d: Values, baud: usize) -> Result<Addition, &'static str> {
        let bits = nbits(baud)?;
        if d.len() != bits + 2 * SLIP || d.iter().any(|v| !v.is_finite() || v.abs() > 1e12) {
            return Err("expected finite bounded softs with frame plus 16 slots");
        }
        let next = self.next_copy.checked_add(1).ok_or("copy ID overflow")?;
        let lane = &mut self.lanes[baud / 100 - 1];
        let mut shift = 0;
        let mut correlations = ArrayVec::new();
        lane.flipped = false;
        if !lane.copies.is_empty() {
            let sum = lane.sum();
            let mut best = -1.0;
            for s in -(SLIP as i32)..=SLIP as i32 {
                let moved = slid(&d, s);
                let score = sum.iter().zip(&moved).map(|(a, b)| a * b).sum::<f64>();
                correlations.push(score);
                if score.abs() > best {
                    best = score.abs();
                    shift = s;
                    lane.flipped = score < 0.0;
                }
            }
        }
        let mut values = slid(&d, shift);
        if lane.flipped {
            for v in &mut values {
                *v = -*v;
            }
        }
        let copy = Copy {
            id: self.next_copy,
            shift,
            flipped: lane.flipped,
            values,
        };
        self.next_copy = next;
        if lane.copies.capacity() == 0 {
            lane.copies = lease(COPIES + 1);
        }
        lane.copies.push(copy.clone());
        let evicted = if lane.copies.len() > COPIES {
            Some(lane.copies.remove(0).id)
        } else {
            None
        };
        let mut out = Addition {
            baud,
            copy,
            correlations,
            evicted,
            lane: lane.clone(),
            trials: Lease::default(),
            selected: None,
        };
        if lane.copies.len() >= 2 {
            // Each origin, both polarities.
            out.trials = lease(2 * (2 * SLIP + 1));
            let sum = lane.sum();
            'origins: for origin in 0..=2 * SLIP {
                for invert in [false, true] {
                    let mut row: Row = std::iter::repeat_n(0, bits / 8).collect();
                    for b in 0..bits {
                        row[b / 8] |= u8::from((sum[origin + b] > 0.0) ^ invert) << (b % 8);
                    }
                    let crc = if matches!(row[0], 0x55 | 0xaa) {
                        Some((
                            Variant::X25.checksum(&row[1..row.len() - 2], false),
                            u16::from_le_bytes([row[row.len() - 2], row[row.len() - 1]]),
                        ))
                    } else {
                        None
                    };
                    out.trials.push(Trial {
                        origin,
                        invert,
                        row: row.clone(),
                        crc,
                    });
                    if crc.is_some_and(|(a, b)| a == b) {
                        out.selected = Some(Combined {
                            row,
                            baud,
                            origin,
                            invert: invert ^ lane.flipped,
                        });
                        break 'origins;
                    }
                }
            }
        }
        if out.selected.is_some() {
            self.clear();
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slips_and_first_maximum() {
        assert_eq!(slid(&[1., 2., 3.], -1).as_slice(), [2., 3., 0.]);
        assert_eq!(slid(&[1., 2., 3.], 1).as_slice(), [0., 1., 2.]);
        let mut memory = Memory::default();
        for i in 0..6 {
            let addition = memory
                .add(std::iter::repeat_n(0., 112).collect(), 100)
                .unwrap();
            assert_eq!(addition.copy.shift, if i == 0 { 0 } else { -8 });
            assert_eq!(addition.evicted, if i >= 4 { Some(i - 4) } else { None });
        }
        assert_eq!(
            memory.lanes[0]
                .copies
                .iter()
                .map(|c| c.id)
                .collect::<Vec<_>>(),
            [2, 3, 4, 5]
        );
        assert!(memory.lanes[1].copies.is_empty());
    }
}
