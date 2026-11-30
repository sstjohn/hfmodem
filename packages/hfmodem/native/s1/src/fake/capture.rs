// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::collections::VecDeque;

use hfmodem_engine::boundary::{
    ArithmeticFault, CaptureBlock, CaptureFault, CapturePoll, CaptureSource, Digest, Gap, MonoNs,
    SampleClock, SampleFormat, SampleRange, Sequence, StampQuality, StreamId,
};

use super::clock::FakeClocks;
use crate::digest::sha256;

pub const DEFAULT_BLOCK_FRAMES: u32 = 128;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Fault {
    /// The next blocks take these sizes, ahead of any queued by the script.
    Blocks {
        frames: Vec<u32>,
    },
    /// Publication only: samples and stamps are unchanged.
    Delay {
        block_seq: u64,
        ns: i64,
    },
    /// The driver overwrote these samples; reported as a known gap.
    Overwrite {
        range: SampleRange,
    },
    /// `lost` tape frames vanish uncounted and a loss epoch opens.
    UnknownGap {
        lost: u32,
        uncertainty_samples: u64,
    },
    Eof {
        final_sample: i64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WavError {
    NotRiffWave,
    MissingChunk,
    /// Only 16-bit integer PCM at 48 kHz.
    Unsupported,
    Truncated,
}

/// Channel 0 of a 16-bit PCM WAV at 48 kHz, scaled as `H/core/wav.py:read`.
pub fn read_wav(bytes: &[u8]) -> Result<(Vec<f32>, u8), WavError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(WavError::NotRiffWave);
    }
    let mut fmt = None;
    let mut data = None;
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = bytes.get(at + 8..at + 8 + len).ok_or(WavError::Truncated)?;
        match id {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        at += 8 + len + (len & 1);
    }
    let (fmt, data) = (
        fmt.ok_or(WavError::MissingChunk)?,
        data.ok_or(WavError::MissingChunk)?,
    );
    if fmt.len() < 16 {
        return Err(WavError::Truncated);
    }
    let u16_at = |i: usize| u16::from_le_bytes([fmt[i], fmt[i + 1]]);
    let tag = u16_at(0);
    let channels = u16_at(2);
    let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
    let bits = u16_at(14);
    let pcm_tag = tag == 1 || (tag == 0xFFFE && fmt.len() >= 26 && u16_at(24) == 1);
    if !pcm_tag || bits != 16 || rate != 48_000 || channels == 0 || channels > 255 {
        return Err(WavError::Unsupported);
    }
    let stride = 2 * usize::from(channels);
    if data.len() % stride != 0 {
        return Err(WavError::Truncated);
    }
    let pcm = data
        .chunks_exact(stride)
        .map(|f| f32::from(i16::from_le_bytes([f[0], f[1]])) / 32768.0)
        .collect();
    Ok((pcm, channels as u8))
}

/// An r5 tape played from sample zero in scripted blocks.
pub struct TapeCapture {
    clocks: FakeClocks,
    stream: StreamId,
    pcm: Vec<f32>,
    source_channels: u8,
    format: SampleFormat,
    refused: Option<CaptureFault>,
    planned: VecDeque<u32>,
    pos: usize,
    next_begin: i64,
    seq: Sequence,
    offered: Option<MonoNs>,
    blocks_fault: Option<u32>,
    delays: Vec<(u32, u64, i64)>,
    overwrites: Vec<(u32, SampleRange)>,
    unknown_gap: Option<(u32, u32, u64)>,
    eof_at: Option<(u32, i64)>,
    final_sample: Option<i64>,
    seen: Vec<u32>,
}

struct Next {
    begin: i64,
    frames: u32,
    overwrite: Option<usize>,
    skip: usize,
    gap: Gap,
    opens_loss_epoch: bool,
    adc: Option<(MonoNs, MonoNs)>,
    publish: MonoNs,
    callback: MonoNs,
    delay_fault: Option<u32>,
}

enum Step {
    Block(Next),
    Eof(Vec<u32>),
    Refuse(CaptureFault),
}

impl TapeCapture {
    /// Verifies `tape_id` first; a mismatch latches `Refused(TapeMismatch)`.
    pub fn open(
        wav: &[u8],
        tape_id: Digest,
        clocks: FakeClocks,
        stream: StreamId,
    ) -> Result<Self, WavError> {
        let (pcm, source_channels, refused) = if sha256(wav) == tape_id {
            let (pcm, ch) = read_wav(wav)?;
            (pcm, ch, None)
        } else {
            (Vec::new(), 0, Some(CaptureFault::TapeMismatch))
        };
        Ok(Self::new(
            clocks,
            stream,
            pcm,
            source_channels,
            SampleFormat::I16,
            refused,
        ))
    }

    /// A derived mono little-endian f32 stream named by its digest, such as
    /// the IRS tape retuned onto our pair; its samples are taken as they are.
    pub fn open_f32(
        bytes: &[u8],
        digest: Digest,
        clocks: FakeClocks,
        stream: StreamId,
    ) -> Result<Self, WavError> {
        if bytes.len() % 4 != 0 {
            return Err(WavError::Truncated);
        }
        let (pcm, refused) = if sha256(bytes) == digest {
            let pcm = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            (pcm, None)
        } else {
            (Vec::new(), Some(CaptureFault::TapeMismatch))
        };
        Ok(Self::new(
            clocks,
            stream,
            pcm,
            1,
            SampleFormat::F32,
            refused,
        ))
    }

    fn new(
        clocks: FakeClocks,
        stream: StreamId,
        pcm: Vec<f32>,
        source_channels: u8,
        format: SampleFormat,
        refused: Option<CaptureFault>,
    ) -> Self {
        Self {
            clocks,
            stream,
            pcm,
            source_channels,
            format,
            refused,
            planned: VecDeque::new(),
            pos: 0,
            next_begin: 0,
            seq: Sequence::default(),
            offered: None,
            blocks_fault: None,
            delays: Vec::new(),
            overwrites: Vec::new(),
            unknown_gap: None,
            eof_at: None,
            final_sample: None,
            seen: Vec::new(),
        }
    }

    pub fn clocks(&self) -> &FakeClocks {
        &self.clocks
    }

    pub fn clocks_mut(&mut self) -> &mut FakeClocks {
        &mut self.clocks
    }

    /// A script `block` line; with none queued, blocks are
    /// [`DEFAULT_BLOCK_FRAMES`]. A zero-frame block is refused when reached.
    pub fn push_block(&mut self, frames: u32) {
        self.planned.push_back(frames);
    }

    pub fn apply(&mut self, fault_id: u32, fault: &Fault) {
        match fault {
            Fault::Blocks { frames } => {
                for &f in frames.iter().rev() {
                    self.planned.push_front(f);
                }
                self.blocks_fault = Some(fault_id);
            }
            Fault::Delay { block_seq, ns } => self.delays.push((fault_id, *block_seq, *ns)),
            Fault::Overwrite { range } => self.overwrites.push((fault_id, *range)),
            Fault::UnknownGap {
                lost,
                uncertainty_samples,
            } => self.unknown_gap = Some((fault_id, *lost, *uncertainty_samples)),
            Fault::Eof { final_sample } => self.eof_at = Some((fault_id, *final_sample)),
        }
    }

    pub fn faults_seen(&self) -> &[u32] {
        &self.seen
    }

    fn plan(&self, now: MonoNs) -> Step {
        let early_eof = |at: i64| self.eof_at.filter(|&(_, s)| at >= s).map(|(id, _)| id);
        if let Some(id) = early_eof(self.next_begin) {
            return Step::Eof(vec![id]);
        }
        if self.pos >= self.pcm.len() {
            return Step::Eof(Vec::new());
        }
        let mut begin = self.next_begin;
        let mut skip = 0usize;
        let mut gap = Gap::None;
        let mut opens_loss_epoch = false;
        let mut gap_faults = Vec::new();
        let overwrite = self.overwrites.iter().position(|(_, r)| r.begin() == begin);
        if let Some(i) = overwrite {
            let (id, r) = self.overwrites[i];
            skip += r.len() as usize;
            begin = r.end();
            gap = Gap::Known(r.len());
            gap_faults.push(id);
        }
        // An unknown gap wins the report: the consumer can no longer count.
        if let Some((id, lost, uncertainty_samples)) = self.unknown_gap {
            skip += lost as usize;
            gap = Gap::Unknown {
                uncertainty_samples,
            };
            opens_loss_epoch = true;
            gap_faults.push(id);
        }
        // A gap that runs past the tape or the scripted EOF ends the stream at
        // the last delivered sample.
        if self.pos + skip >= self.pcm.len() {
            return Step::Eof(gap_faults);
        }
        if let Some(id) = early_eof(begin) {
            gap_faults.push(id);
            return Step::Eof(gap_faults);
        }
        let scripted = self
            .planned
            .front()
            .copied()
            .unwrap_or(DEFAULT_BLOCK_FRAMES);
        if scripted == 0 {
            return Step::Refuse(CaptureFault::EmptyBlock);
        }
        let remaining = self.pcm.len() - (self.pos + skip);
        let mut frames = scripted.min(u32::try_from(remaining).unwrap_or(u32::MAX));
        let mut cut = |limit: i64| {
            if limit > begin {
                frames = frames.min(u32::try_from(limit - begin).unwrap_or(u32::MAX));
            }
        };
        for (_, r) in &self.overwrites {
            cut(r.begin());
        }
        if let Some((_, s)) = self.eof_at {
            cut(s);
        }
        match self.stamps(now, begin, frames) {
            Ok((adc, callback, publish, delay_fault)) => Step::Block(Next {
                begin,
                frames,
                overwrite,
                skip,
                gap,
                opens_loss_epoch,
                adc,
                publish,
                callback,
                delay_fault,
            }),
            Err(f) => Step::Refuse(CaptureFault::Arithmetic(f)),
        }
    }

    /// A block is stamped at its first sample and at its exclusive end edge.
    /// Unmapped, it is delivered from the host time it was first offered.
    fn stamps(
        &self,
        now: MonoNs,
        begin: i64,
        frames: u32,
    ) -> Result<(Option<(MonoNs, MonoNs)>, MonoNs, MonoNs, Option<u32>), ArithmeticFault> {
        let end = begin
            .checked_add(i64::from(frames))
            .ok_or(ArithmeticFault::Overflow)?;
        let map = self.clocks.map();
        let true_adc = map
            .to_ns(begin)
            .and_then(|b| Ok((b, map.edge_to_ns(end)?)))
            .ok();
        // Delivery follows the true ADC time, so a future stamp lands ahead of it.
        let callback = true_adc.map_or(self.offered.unwrap_or(now), |(_, e)| e);
        let future = self.clocks.peek_future_stamp()?;
        let shift = |t: MonoNs| t.0.checked_add(future).map(MonoNs);
        let adc = match true_adc {
            Some((b, e)) => Some((
                shift(b).ok_or(ArithmeticFault::Overflow)?,
                shift(e).ok_or(ArithmeticFault::Overflow)?,
            )),
            None => None,
        };
        let delay = self
            .delays
            .iter()
            .find(|&&(_, seq, _)| seq == self.seq.next());
        let publish = callback
            .0
            .checked_add(delay.map_or(0, |d| d.2))
            .map(MonoNs)
            .ok_or(ArithmeticFault::Overflow)?;
        Ok((adc, callback, publish, delay.map(|d| d.0)))
    }
}

impl CaptureSource for TapeCapture {
    fn poll(&mut self, now: MonoNs, out: &mut [f32]) -> CapturePoll {
        if let Some(f) = self.refused {
            return CapturePoll::Refused(f);
        }
        if let Some(final_sample) = self.final_sample {
            return CapturePoll::Eof { final_sample };
        }
        let next = match self.plan(now) {
            Step::Block(next) => next,
            Step::Eof(faults) => {
                self.seen.extend(faults);
                self.final_sample = Some(self.next_begin);
                return CapturePoll::Eof {
                    final_sample: self.next_begin,
                };
            }
            Step::Refuse(f) => {
                self.refused = Some(f);
                return CapturePoll::Refused(f);
            }
        };
        if next.frames as usize > out.len() {
            self.refused = Some(CaptureFault::BlockExceedsBuffer);
            return CapturePoll::Refused(CaptureFault::BlockExceedsBuffer);
        }
        if next.publish > now {
            self.offered.get_or_insert(now);
            return CapturePoll::Pending { next: next.publish };
        }
        // The map carries the loss epoch, so blocks and sinks agree on it.
        if next.opens_loss_epoch
            && let Err(f) = self.clocks.open_loss_epoch()
        {
            self.refused = Some(CaptureFault::Arithmetic(f));
            return CapturePoll::Refused(CaptureFault::Arithmetic(f));
        }

        let begin = next.begin;
        if let Some(i) = next.overwrite {
            let (id, _) = self.overwrites.remove(i);
            self.seen.push(id);
        }
        if let Some((id, ..)) = self.unknown_gap.take() {
            self.seen.push(id);
        }
        self.clocks.take_future_stamp();
        if let Some(id) = next.delay_fault {
            self.seen.push(id);
        }
        if let Some(id) = self.blocks_fault.take() {
            self.seen.push(id);
        }

        let start = self.pos + next.skip;
        let n = next.frames as usize;
        out[..n].copy_from_slice(&self.pcm[start..start + n]);
        self.planned.pop_front();
        self.pos = start + n;
        self.next_begin = begin + i64::from(next.frames);
        self.offered = None;

        let map = self.clocks.map();
        let stamped = next.adc.is_some();
        CapturePoll::Block(CaptureBlock {
            block_seq: self.seq.issue().expect("block count fits u64"),
            stream: self.stream,
            sample_begin: begin,
            frame_count: next.frames,
            source_channels: self.source_channels,
            channel: 0,
            format: self.format,
            adc_begin_ns: next.adc.map(|a| a.0),
            adc_end_ns: next.adc.map(|a| a.1),
            capture_uncertainty_ns: stamped.then_some(map.uncertainty_ns),
            stamp_quality: if stamped {
                map.quality
            } else {
                StampQuality::Unknown
            },
            callback_entry_ns: next.callback,
            delivery_publish_ns: next.publish,
            epochs: map.epochs,
            gap_before: next.gap,
            status: 0,
        })
    }
}
