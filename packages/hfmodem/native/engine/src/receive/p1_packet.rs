// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use arrayvec::ArrayVec;

use super::coordinates::Frequency;
use super::crc::Variant;
use super::p1_tones::{Arithmetic, MarkSpace, Readout, Series, StreamPair, ToneBank};
use super::trials;
use super::work::{Lease, lease, leased};
use crate::boundary::{
    CandidateKey, TRIAL_CRC, TRIAL_DEDUP, TRIAL_EYE, TRIAL_PREFIX, TrialSelection,
};

/// The gates a candidate that passed the CRC failed.
fn gate_reasons(e: &Evidence) -> u8 {
    (if e.prefix_ok { 0 } else { TRIAL_PREFIX }) | (if e.eye > 0.50 { 0 } else { TRIAL_EYE })
}

pub const SYNC: &str = "RX_STAGE:p1.sync_timing:v1";
pub const DEMOD: &str = "RX_STAGE:p1.demod_softs:v1";
pub const CRC: &str = "RX_STAGE:p1.fec_crc:v1";
pub const DECISION: &str = "RX_STAGE:p1.decision:v1";
/// A frame holds at most 24 bytes.
pub type Bytes = ArrayVec<u8, 24>;
pub type Key = (usize, u8, Bytes);

pub fn live_trace_bytes() -> usize {
    2 * (4096 * (2 * size_of::<usize>() + size_of::<f64>())
        + 16384 * (size_of::<usize>() + 24 + 4 + size_of::<f64>()))
        + 2 * 16384 * (2 + 2 * size_of::<usize>())
        + 256 * (size_of::<Evidence>() + 32 * 8 + 3 * 32)
        + 128 * (size_of::<Packet>() + 3 * 24)
        + 256 * (size_of::<Key>() + 32)
        + 65536
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 0 {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    } else {
        values[n / 2]
    }
}

pub fn head(baud: usize) -> ArrayVec<u8, 3> {
    let mut bytes: ArrayVec<u8, 3> =
        std::iter::repeat_n(0, if baud == 100 { 2 } else { 3 }).collect();
    for bit in 0..if baud == 100 { 12 } else { 24 } {
        let source = if baud == 100 { bit } else { bit / 2 };
        bytes[bit / 8] |= (((0x34b >> source) & 1) as u8) << (bit % 8);
    }
    bytes
}

pub struct Prepared {
    pub baud: usize,
    pub nbytes: usize,
    pub onsets: Lease<usize>,
    pub onset_margins: Lease<f64>,
    pub starts: Lease<usize>,
    pub edge: Lease<usize>,
    pub frames: Lease<u8>,
    pub masks: [Lease<u8>; 4],
    pub hard_margins: Lease<f64>,
    pub tones: Series,
}

impl Prepared {
    fn env(&self, i: usize) -> f64 {
        self.tones.magnitudes[i][0] as f64 + self.tones.magnitudes[i][1] as f64
    }

    fn prepare(baud: usize, tones: Series) -> Result<Self, &'static str> {
        super::work::complete(Self::prepare_work(baud, tones))
    }

    async fn prepare_work(baud: usize, tones: Series) -> Result<Self, &'static str> {
        let sps = 48000 / baud;
        let nbytes = if baud == 100 { 12 } else { 24 };
        let mut read = Self {
            baud,
            nbytes,
            onsets: Lease::default(),
            onset_margins: Lease::default(),
            starts: Lease::default(),
            edge: Lease::default(),
            frames: Lease::default(),
            masks: Default::default(),
            hard_margins: Lease::default(),
            tones,
        };
        let n = read.tones.magnitudes.len();
        let mut maximum = 0.0f64;
        for lo in (0..n).step_by(256) {
            for i in lo..(lo + 256).min(n) {
                maximum = maximum.max(read.env(i));
            }
            super::work::checkpoint().await;
        }
        let mut hot = false;
        let mut count = 0;
        for i in 0..n {
            let next = read.env(i) - 0.3 * maximum > 0.0;
            count += usize::from(next && !hot);
            hot = next;
            if i % 128 == 127 {
                super::work::checkpoint().await;
            }
        }
        super::p1_live_memory::trace_limit(count, 4096)?;
        read.onsets = lease(count);
        read.onset_margins = lease(count);
        read.edge = lease(count + 1);
        read.edge.push(0);
        hot = false;
        for i in 0..n {
            let margin = read.env(i) - 0.3 * maximum;
            let next = margin > 0.0;
            if next && !hot {
                read.onsets.push(i);
                read.onset_margins.push(margin);
            }
            hot = next;
            if i % 256 == 255 {
                super::work::checkpoint().await;
            }
        }
        let mut count = 0;
        for &onset in &read.onsets {
            let lo = onset.saturating_sub(6 * sps);
            count += (lo..=onset + 6 * sps)
                .step_by(sps / 8)
                .filter(|&start| start + (nbytes * 8 - 1) * sps < n)
                .count();
            super::work::checkpoint().await;
        }
        super::p1_live_memory::trace_limit(count, 16384)?;
        read.starts = super::work::prepared_capacity(count).await;
        for &onset in &read.onsets {
            let lo = onset.saturating_sub(6 * sps);
            for start in (lo..=onset + 6 * sps).step_by(sps / 8) {
                if start + (nbytes * 8 - 1) * sps < n {
                    read.starts.push(start);
                }
            }
            read.edge.push(read.starts.len());
            super::work::checkpoint().await;
        }
        let skips = [1, head(baud).len()];
        read.frames = super::work::prepared_capacity(read.starts.len() * nbytes).await;
        read.hard_margins = super::work::prepared_capacity(read.starts.len()).await;
        for mask in &mut read.masks {
            *mask = super::work::prepared_capacity(read.starts.len()).await;
        }
        for &start in &read.starts {
            let mut storage = [0; 24];
            let row = &mut storage[..nbytes];
            let mut margin = f64::INFINITY;
            for (byte_index, byte) in row.iter_mut().enumerate() {
                for bit in 0..8 {
                    let [mark, space] = read.tones.powers[start + (byte_index * 8 + bit) * sps];
                    *byte |= u8::from(mark > space) << bit;
                    margin = margin.min((mark as f64 - space as f64).abs());
                }
            }
            read.hard_margins.push(margin);
            for (pass, &skip) in skips.iter().enumerate() {
                for polarity in 0..2 {
                    let mask = if polarity == 0 { 0 } else { 0xff };
                    let computed = Variant::X25.checksum(&row[skip..nbytes - 2], polarity != 0);
                    let expected =
                        u16::from_le_bytes([row[nbytes - 2] ^ mask, row[nbytes - 1] ^ mask]);
                    read.masks[pass * 2 + polarity].push(u8::from(computed == expected));
                }
            }
            read.frames.extend_from_slice(row);
            if read.hard_margins.len() % 16 == 0 {
                super::work::checkpoint().await;
            }
        }
        Ok(read)
    }

    fn evidence(&self, index: usize, breakin: bool, invert: bool) -> Evidence {
        let sps = 48000 / self.baud;
        let start = self.starts[index];
        let mut env: ArrayVec<f64, 192> = (0..self.nbytes * 8)
            .map(|b| self.env(start + b * sps))
            .collect();
        let floor = 0.25 * median(&mut env);
        let mut ratios: ArrayVec<f64, 192> = (0..self.nbytes * 8)
            .map(|b| {
                let [m, s] = self.tones.magnitudes[start + b * sps].map(f64::from);
                (m - s).abs() / (m + s).max(1e-12)
            })
            .collect();
        let eye = median(&mut ratios);
        let wants: ArrayVec<ArrayVec<u8, 3>, 2> = if breakin {
            [head(self.baud)].into_iter().collect()
        } else {
            [[0x55], [0xaa]]
                .iter()
                .map(|w| w.iter().copied().collect())
                .collect()
        };
        let width = wants[0].len() * 8;
        let mut leading = true;
        let mut up = ArrayVec::new();
        let mut eaten = ArrayVec::new();
        let mut bits = ArrayVec::new();
        let mut prefix_margins = ArrayVec::new();
        for b in 0..width {
            let i = start + b * sps;
            let margin = self.env(i) - floor;
            let present = margin > 0.0;
            leading &= !present;
            up.push(present);
            eaten.push(leading);
            let [m, s] = self.tones.powers[i];
            bits.push((m > s) ^ invert);
            prefix_margins.push(margin);
        }
        let word_ok = wants
            .iter()
            .any(|w| (0..width).all(|b| bits[b] == (w[b / 8] & (1 << (b % 8)) != 0) || eaten[b]));
        let prefix_ok = word_ok
            && up.iter().zip(&eaten).all(|(&u, &e)| u || e)
            && up.iter().filter(|&&u| u).count() >= 2;
        Evidence {
            index,
            invert,
            eye,
            floor,
            prefix_margins,
            bits,
            up,
            eaten,
            prefix_ok,
        }
    }
}

pub struct Evidence {
    pub index: usize,
    pub invert: bool,
    pub eye: f64,
    pub floor: f64,
    pub prefix_margins: ArrayVec<f64, 24>,
    pub bits: ArrayVec<bool, 24>,
    pub up: ArrayVec<bool, 24>,
    pub eaten: ArrayVec<bool, 24>,
    pub prefix_ok: bool,
}

const STATUS_QRT: u8 = 0x80;

pub fn packet_payload(field: Bytes, status: u8) -> Bytes {
    // QRT fill occupies fixed positions within the body.
    if status & STATUS_QRT != 0 || matches!((status >> 2) & 3, 1 | 2) {
        field
    } else {
        field.into_iter().filter(|&b| b != 0x1e).collect()
    }
}

#[cfg_attr(test, derive(PartialEq))]
pub struct Packet {
    pub read: usize,
    pub evidence: usize,
    pub payload: Bytes,
    pub status: u8,
    pub header: u8,
    pub baud: usize,
    pub invert: bool,
    pub breakin: bool,
    pub start: usize,
    pub key: Key,
}

pub struct Pass {
    pub evidence: Lease<Lease<Evidence>>,
    pub packets: Lease<Packet>,
    pub masks: Lease<[Lease<u8>; 2]>,
}

fn select(reads: &[Prepared], breakin: bool, limit: usize) -> Result<Pass, &'static str> {
    super::work::complete(select_work(reads, breakin, limit))
}

async fn select_work(
    reads: &[Prepared],
    breakin: bool,
    limit: usize,
) -> Result<Pass, &'static str> {
    let mut pass = Pass {
        evidence: lease(reads.len()),
        packets: lease(limit.min(128)),
        masks: lease(reads.len()),
    };
    let from = trials::len();
    // At most one more key than packets, each a new one, so a scan is short.
    let mut seen: Lease<Key> = lease(limit.min(128) + 1);
    for (read_id, read) in reads.iter().enumerate() {
        let mut masks = [
            super::work::collect(read.masks[usize::from(breakin) * 2].iter().copied()).await,
            super::work::collect(read.masks[usize::from(breakin) * 2 + 1].iter().copied()).await,
        ];
        let mut evidence_ids = [
            super::work::collect(std::iter::repeat_n(0, read.starts.len())).await,
            super::work::collect(std::iter::repeat_n(0, read.starts.len())).await,
        ];
        let mut evidence_count = 0;
        for mask in &masks {
            for chunk in mask.chunks(128) {
                evidence_count += chunk.iter().filter(|&&m| m != 0).count();
                super::work::checkpoint().await;
            }
        }
        super::p1_live_memory::trace_limit(evidence_count, 128)?;
        let mut evidence = lease(evidence_count);
        for polarity in 0..2 {
            for i in 0..read.starts.len() {
                if i % 64 == 0 {
                    super::work::checkpoint().await;
                }
                if masks[polarity][i] == 0 {
                    continue;
                }
                let e = read.evidence(i, breakin, polarity != 0);
                masks[polarity][i] = u8::from(e.prefix_ok && e.eye > 0.50);
                evidence_ids[polarity][i] = evidence.len();
                evidence.push(e);
            }
        }
        for (onset, edge) in read.edge.windows(2).enumerate() {
            for polarity in 0..2 {
                for i in edge[0]..edge[1] {
                    if i % 64 == 0 {
                        super::work::checkpoint().await;
                    }
                    let key = CandidateKey {
                        pass: u8::from(breakin),
                        baud: read.baud as u16,
                        onset: onset as u32,
                        polarity: polarity as u8,
                        start: read.starts[i] as i64,
                    };
                    if masks[polarity][i] == 0 {
                        let reasons = if read.masks[usize::from(breakin) * 2 + polarity][i] == 0 {
                            TRIAL_CRC
                        } else {
                            gate_reasons(&evidence[evidence_ids[polarity][i]])
                        };
                        trials::push(key, reasons, TrialSelection::Rejected)?;
                        continue;
                    }
                    let mask = if polarity == 0 { 0 } else { 0xff };
                    let row: Bytes = read.frames[i * read.nbytes..(i + 1) * read.nbytes]
                        .iter()
                        .map(|b| b ^ mask)
                        .collect();
                    let skip = if breakin { head(read.baud).len() } else { 1 };
                    let status = row[read.nbytes - 3];
                    let field = Bytes::try_from(&row[skip..read.nbytes - 3]).unwrap();
                    let id = (read.baud, status, field.clone());
                    if seen.contains(&id) {
                        trials::push(key, TRIAL_DEDUP, TrialSelection::Rejected)?;
                        continue;
                    }
                    seen.push(id.clone());
                    trials::push(key, 0, TrialSelection::Selected)?;
                    super::p1_live_memory::trace_limit(pass.packets.len() + 1, 128)?;
                    if pass.packets.len() == limit {
                        return Err("packet observation limit exceeded");
                    }
                    let payload = packet_payload(field, status);
                    pass.packets.push(Packet {
                        read: read_id,
                        evidence: evidence_ids[polarity][i],
                        payload,
                        status,
                        header: row[0],
                        baud: read.baud,
                        invert: polarity != 0,
                        breakin,
                        start: read.starts[i],
                        key: id,
                    });
                }
            }
        }
        pass.evidence.push(evidence);
        pass.masks.push(masks);
    }
    trials::order_from(from).await;
    Ok(pass)
}

pub fn rolling(
    samples: &[f32],
    arithmetic: Arithmetic,
    limit: usize,
) -> Result<Vec<Packet>, &'static str> {
    super::work::complete(rolling_work(
        samples,
        &mut MarkSpace::request(arithmetic),
        limit,
    ))
    .map(Lease::into_vec)
}

pub async fn rolling_work(
    samples: &[f32],
    marks: &mut MarkSpace<'_, impl StreamPair>,
    limit: usize,
) -> Result<Lease<Packet>, &'static str> {
    let mut bank = marks.bank_work(0, samples, 0, 0..samples.len()).await?;
    let mut reads = lease(2);
    for baud in [100, 200] {
        let read = Prepared::prepare_work(
            baud,
            bank.read_work(
                0,
                samples.len(),
                48000 / baud,
                false,
                Readout::MagnitudesAndPowers,
            )
            .await?,
        )
        .await?;
        if !read.starts.is_empty() {
            reads.push(read);
        }
    }
    Ok(select_work(&reads, false, limit).await?.packets)
}

pub fn expected(samples: &[f32], arithmetic: Arithmetic) -> Result<Option<Packet>, &'static str> {
    super::work::complete(expected_work(samples, &mut MarkSpace::request(arithmetic)))
}

/// The first packet in N4026's streaming order. While trial rows record
/// (design §4.2), a pass that finds one is still read to its end, as the
/// reference enumerates it, and the pass after it is marked unconsumed.
pub async fn expected_work(
    samples: &[f32],
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> Result<Option<Packet>, &'static str> {
    let recording = trials::active();
    let from = trials::len();
    let mut bank = marks.bank_work(0, samples, 0, 0..samples.len()).await?;
    let mut found = None;
    for (pass, breakin) in [false, true].into_iter().enumerate() {
        let pass_from = trials::len();
        let mut seen = ArrayVec::<(usize, u8, ArrayVec<u8, 24>), 128>::new();
        for baud in [100, 200] {
            let sps = 48000 / baud;
            let nbytes = if baud == 100 { 12 } else { 24 };
            let tones = bank
                .read_work(0, samples.len(), sps, false, Readout::MagnitudesAndPowers)
                .await?;
            let mut read = Prepared {
                baud,
                nbytes,
                tones,
                onsets: Lease::default(),
                onset_margins: Lease::default(),
                starts: leased([0]),
                edge: Lease::default(),
                frames: Lease::default(),
                masks: Default::default(),
                hard_margins: Lease::default(),
            };
            let n = read.tones.magnitudes.len();
            let mut maximum = 0.0f64;
            for lo in (0..n).step_by(256) {
                for i in lo..(lo + 256).min(n) {
                    maximum = maximum.max(read.env(i));
                }
                super::work::checkpoint().await;
            }
            let mut hot = false;
            let mut rises = 0u32;
            for onset in 0..n {
                let next = read.env(onset) - 0.3 * maximum > 0.0;
                let rising = next && !hot;
                hot = next;
                if onset % 256 == 0 {
                    super::work::checkpoint().await;
                }
                if !rising {
                    continue;
                }
                let onset_index = rises;
                rises += 1;
                let lo = onset.saturating_sub(6 * sps);
                for polarity in 0..2 {
                    for start in (lo..=onset + 6 * sps).step_by(sps / 8) {
                        if start + (nbytes * 8 - 1) * sps >= n {
                            continue;
                        }
                        super::work::checkpoint().await;
                        let key = CandidateKey {
                            pass: pass as u8,
                            baud: baud as u16,
                            onset: onset_index,
                            polarity: polarity as u8,
                            start: start as i64,
                        };
                        let mut storage = [0u8; 24];
                        let row = &mut storage[..nbytes];
                        for (byte_index, byte) in row.iter_mut().enumerate() {
                            for bit in 0..8 {
                                let [mark, space] =
                                    read.tones.powers[start + (byte_index * 8 + bit) * sps];
                                *byte |= u8::from(mark > space) << bit;
                            }
                        }
                        let skip = if breakin { head(baud).len() } else { 1 };
                        let mask = if polarity == 0 { 0 } else { 0xff };
                        let computed = Variant::X25.checksum(&row[skip..nbytes - 2], polarity != 0);
                        let expected =
                            u16::from_le_bytes([row[nbytes - 2] ^ mask, row[nbytes - 1] ^ mask]);
                        if computed != expected {
                            trials::push(key, TRIAL_CRC, TrialSelection::Rejected)?;
                            continue;
                        }
                        read.starts[0] = start;
                        let e = read.evidence(0, breakin, polarity != 0);
                        if !(e.prefix_ok && e.eye > 0.50) {
                            trials::push(key, gate_reasons(&e), TrialSelection::Rejected)?;
                            continue;
                        }
                        for b in row.iter_mut() {
                            *b ^= mask;
                        }
                        let status = row[nbytes - 3];
                        let field = Bytes::try_from(&row[skip..nbytes - 3]).unwrap();
                        if recording {
                            let id = (baud, status, field.iter().copied().collect());
                            if seen.contains(&id) {
                                trials::push(key, TRIAL_DEDUP, TrialSelection::Rejected)?;
                                continue;
                            }
                            seen.try_push(id)
                                .map_err(|_| "packet observation limit exceeded")?;
                            if found.is_some() {
                                trials::push(key, 0, TrialSelection::DiscardedAfterFirst)?;
                                continue;
                            }
                            trials::push(key, 0, TrialSelection::Selected)?;
                        }
                        let key = (baud, status, field.clone());
                        let payload = packet_payload(field, status);
                        let packet = Packet {
                            read: baud / 100 - 1,
                            evidence: 0,
                            payload,
                            status,
                            header: row[0],
                            baud,
                            invert: polarity != 0,
                            breakin,
                            start,
                            key,
                        };
                        if !recording {
                            return Ok(Some(packet));
                        }
                        found = Some(packet);
                    }
                }
            }
        }
        if found.is_some() {
            if pass == 0 {
                trials::unconsumed(pass_from, 1).await?;
            }
            break;
        }
    }
    trials::order_from(from).await;
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::{TRIAL_ROWS_MAX, TRIAL_UNCONSUMED, TrialRow};

    /// One data (or break-in) frame at sample 4800 over faint noise; `valid`
    /// false breaks its CRC.
    fn framed(baud: usize, invert: bool, breakin: bool, valid: bool) -> Vec<f32> {
        let mut samples: Vec<f32> = (0..60000)
            .map(|i| (i as f32 * 0.71).sin() * 0.004)
            .collect();
        let nbytes = if baud == 100 { 12 } else { 24 };
        let mut row = vec![0x1e; nbytes];
        let prefix = if breakin {
            head(baud).to_vec()
        } else {
            vec![0x55]
        };
        row[..prefix.len()].copy_from_slice(&prefix);
        row[nbytes - 3] = 0;
        let crc = Variant::X25.checksum(&row[prefix.len()..nbytes - 2], false);
        row[nbytes - 2..].copy_from_slice(&crc.to_le_bytes());
        if !valid {
            row[nbytes - 1] ^= 1;
        }
        let mut phase = 0.0f64;
        for bit in 0..nbytes * 8 {
            let mark = (row[bit / 8] & (1 << (bit % 8)) != 0) ^ invert;
            let frequency = if mark { 1400.0 } else { 1600.0 };
            for sample in
                &mut samples[4800 + bit * (48000 / baud)..4800 + (bit + 1) * (48000 / baud)]
            {
                phase += std::f64::consts::TAU * frequency / 48000.0;
                *sample += phase.cos() as f32;
            }
        }
        samples
    }

    fn recorded<T>(f: impl FnOnce() -> T) -> (T, Vec<TrialRow>) {
        let mut rows = Vec::with_capacity(TRIAL_ROWS_MAX);
        let out = trials::recording(&mut rows, f);
        (out, rows)
    }

    #[test]
    fn recorded_rows_leave_the_streamed_packet_alone() {
        for baud in [100, 200] {
            for invert in [false, true] {
                for breakin in [false, true] {
                    for valid in [false, true] {
                        let samples = framed(baud, invert, breakin, valid);
                        let plain = expected(&samples, Arithmetic::Scalar).unwrap();
                        let (with_rows, rows) =
                            recorded(|| expected(&samples, Arithmetic::Scalar).unwrap());
                        let outcome = |p: &Option<Packet>| {
                            p.as_ref().map(|p| {
                                (
                                    p.payload.clone(),
                                    p.status,
                                    p.baud,
                                    p.invert,
                                    p.breakin,
                                    p.start,
                                )
                            })
                        };
                        let case =
                            format!("baud={baud} invert={invert} breakin={breakin} valid={valid}");
                        assert_eq!(outcome(&with_rows), outcome(&plain), "{case}");
                        let order = |t: &TrialRow| {
                            let k = t.key;
                            (k.baud, k.pass, k.polarity, k.onset, k.start)
                        };
                        assert!(
                            rows.windows(2).all(|w| order(&w[0]) < order(&w[1])),
                            "{case}"
                        );
                        let chosen: Vec<_> = rows
                            .iter()
                            .filter(|t| t.selection == TrialSelection::Selected)
                            .collect();
                        let unconsumed = rows.iter().filter(|t| t.reasons == TRIAL_UNCONSUMED);
                        match &plain {
                            Some(p) => {
                                assert_eq!(chosen.len(), 1, "{case}");
                                let k = chosen[0].key;
                                assert_eq!(
                                    (k.baud as usize, k.polarity == 1, k.start as usize, k.pass),
                                    (p.baud, p.invert, p.start, u8::from(p.breakin)),
                                    "{case}"
                                );
                                // A data frame leaves the break-in pass unread.
                                assert_eq!(
                                    unconsumed.count() * 2,
                                    rows.len() * usize::from(!breakin),
                                    "{case}"
                                );
                            }
                            None => {
                                assert!(chosen.is_empty() && unconsumed.count() == 0, "{case}");
                                assert!(rows.iter().all(|t| t.reasons != 0), "{case}");
                            }
                        }
                        // Both passes cover the same candidates.
                        let pass = |n| rows.iter().filter(|t| t.key.pass == n).count();
                        assert_eq!(pass(0), pass(1), "{case}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_rolling_scan_selects_every_packet_it_delivers() {
        let samples = framed(100, false, false, true);
        let (packets, rows) =
            recorded(|| rolling(&samples, Arithmetic::Scalar, usize::MAX).unwrap());
        assert!(!packets.is_empty());
        let chosen: Vec<_> = rows
            .iter()
            .filter(|t| t.selection == TrialSelection::Selected)
            .map(|t| {
                (
                    t.key.baud as usize,
                    t.key.polarity == 1,
                    t.key.start as usize,
                )
            })
            .collect();
        let mut delivered: Vec<_> = packets
            .iter()
            .map(|p| (p.baud, p.invert, p.start))
            .collect();
        delivered.sort();
        let mut chosen_sorted = chosen.clone();
        chosen_sorted.sort();
        assert_eq!(chosen_sorted, delivered);
        assert!(rows.iter().all(|t| t.key.pass == 0));
        assert!(rows.iter().any(|t| t.reasons & TRIAL_CRC != 0));
    }

    #[test]
    fn rows_past_their_cap_are_refused() {
        let mut rows = Vec::with_capacity(4);
        let samples = framed(100, false, false, false);
        let got = trials::recording(&mut rows, || expected(&samples, Arithmetic::Scalar));
        assert_eq!(got.err(), Some("trial rows exceed their cap"));
        assert_eq!(rows.len(), 4);
        assert!(expected(&samples, Arithmetic::Scalar).unwrap().is_none());
    }

    #[test]
    fn streaming_expected_matches_traced_selection() {
        for baud in [100, 200] {
            for invert in [false, true] {
                for breakin in [false, true] {
                    for valid in [false, true] {
                        let samples = framed(baud, invert, breakin, valid);
                        let mut bank = ToneBank::with_arithmetic(
                            0,
                            samples.len(),
                            super::super::p1_connect::fixed_pair(),
                            Arithmetic::Scalar,
                        )
                        .unwrap();
                        bank.push(0, &samples).unwrap();
                        let reads: Vec<_> = [100, 200]
                            .into_iter()
                            .map(|b| {
                                Prepared::prepare(
                                    b,
                                    bank.read(0, samples.len(), 48000 / b, false).unwrap(),
                                )
                                .unwrap()
                            })
                            .collect();
                        let mut traced = None;
                        for b in [false, true] {
                            traced = select(&reads, b, usize::MAX)
                                .unwrap()
                                .packets
                                .drain(..)
                                .next();
                            if traced.is_some() {
                                break;
                            }
                        }
                        let streamed = expected(&samples, Arithmetic::Scalar).unwrap();
                        let outcome = |p: Option<Packet>| {
                            p.map(|p| {
                                (
                                    p.payload, p.status, p.header, p.baud, p.invert, p.breakin,
                                    p.start,
                                )
                            })
                        };
                        assert_eq!(
                            outcome(streamed),
                            outcome(traced),
                            "baud={baud} invert={invert} breakin={breakin} valid={valid}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn only_uncoded_non_qrt_packets_drop_fill() {
        let field = Bytes::try_from(&b"\x1eA\x1eB\x1e"[..]).unwrap();
        for status in [STATUS_QRT | 1, 1 << 2, 2 << 2] {
            assert_eq!(packet_payload(field.clone(), status), field);
        }
        for status in [0, 3 << 2] {
            assert_eq!(packet_payload(field.clone(), status).as_slice(), b"AB");
        }
    }

    #[test]
    fn numpy_median_and_heads() {
        assert_eq!(median(&mut [9.0, 1.0, 2.0, 6.0]), 4.0);
        assert_eq!(median(&mut [9.0, 1.0, 2.0]), 2.0);
        assert_eq!(head(100).as_slice(), [0x4b, 0x03]);
        assert_eq!(head(200).as_slice(), [0xcf, 0x30, 0x0f]);
    }

    fn read_with_eye(high: f32, low: f32) -> Prepared {
        let mut row = vec![0x1e; 12];
        row[0] = 0x55;
        row[9] = 0;
        let crc = Variant::X25.checksum(&row[1..10], false);
        row[10..].copy_from_slice(&crc.to_le_bytes());
        let mut magnitudes = vec![[0.0; 2]; 95 * 480 + 1];
        let mut powers = magnitudes.clone();
        for bit in 0..96 {
            let pair = if row[bit / 8] & (1 << (bit % 8)) != 0 {
                [high, low]
            } else {
                [low, high]
            };
            magnitudes[bit * 480] = pair;
            powers[bit * 480] = pair.map(|v| v * v);
        }
        Prepared {
            baud: 100,
            nbytes: 12,
            onsets: vec![0].into(),
            onset_margins: vec![1.0].into(),
            starts: vec![0].into(),
            edge: vec![0, 1].into(),
            frames: row.into(),
            masks: [
                vec![1].into(),
                vec![0].into(),
                vec![0].into(),
                vec![0].into(),
            ],
            hard_margins: vec![1.0].into(),
            tones: Series {
                support: super::super::coordinates::Span::new(0, 46080).unwrap(),
                padding: (0, 0),
                sums: Lease::default(),
                magnitudes: magnitudes.into(),
                powers: powers.into(),
            },
        }
    }

    fn silence_bit(read: &mut Prepared, bit: usize) {
        read.tones.magnitudes[bit * 480] = [0.0; 2];
        read.tones.powers[bit * 480] = [0.0; 2];
    }

    #[test]
    fn leading_run_exemption_and_presence() {
        let mut read = read_with_eye(10.0, 0.0);
        for bit in 0..6 {
            silence_bit(&mut read, bit);
        }
        let e = read.evidence(0, false, false);
        assert!(e.prefix_ok);
        assert_eq!(
            e.eaten.as_slice(),
            [true, true, true, true, true, true, false, false]
        );
        silence_bit(&mut read, 6);
        assert!(!read.evidence(0, false, false).prefix_ok);
        let mut read = read_with_eye(10.0, 0.0);
        silence_bit(&mut read, 2);
        assert!(!read.evidence(0, false, false).prefix_ok);
        let mut read = read_with_eye(10.0, 0.0);
        read.tones.magnitudes[480] = [2.5, 0.0];
        assert!(!read.evidence(0, false, false).prefix_ok);
    }

    #[test]
    fn strict_eye_and_crc_short_circuit() {
        let read = read_with_eye(3.0, 1.0);
        assert_eq!(read.evidence(0, false, false).eye, 0.5);
        assert!(select(&[read], false, 1).unwrap().packets.is_empty());
        let read = read_with_eye(3.001, 1.0);
        let pass = select(&[read], false, 1).unwrap();
        assert_eq!(pass.packets.len(), 1);
        assert!(pass.packets[0].payload.is_empty());
        let mut read = read_with_eye(3.001, 1.0);
        read.masks[0][0] = 0;
        let pass = select(&[read], false, 1).unwrap();
        assert!(pass.evidence[0].is_empty());
        assert!(pass.packets.is_empty());
    }
}

pub fn read(
    samples: &[f32],
    start: i64,
    arithmetic_id: &str,
    observation_limit: usize,
) -> Result<(Vec<Prepared>, [Pass; 2]), &'static str> {
    let mut bank = ToneBank::with_arithmetic(
        start,
        samples.len(),
        [Frequency::new(1400, 1)?, Frequency::new(1600, 1)?],
        Arithmetic::from_id(arithmetic_id)?,
    )?;
    bank.push(start, samples)?;
    let mut reads = Vec::new();
    for (baud, sps) in [(100, 480), (200, 240)] {
        // Powers preserve the hard decision without a rounded square-root tie.
        let mut tones = bank.read(start, samples.len(), sps, false)?;
        tones.sums.clear();
        let prepared = Prepared::prepare(baud, tones)?;
        if !prepared.starts.is_empty() {
            reads.push(prepared);
        }
    }
    let passes = [
        select(&reads, false, observation_limit)?,
        select(&reads, true, observation_limit)?,
    ];
    Ok((reads, passes))
}
