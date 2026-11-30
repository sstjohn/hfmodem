// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use arrayvec::ArrayVec;

use crate::boundary::{CaptureBlock, Epochs, Gap, RxFault, SampleRange, Sequence};

pub(crate) const SEGMENT: i64 = 4096;
const MARKS: usize = 64;

/// The raw capture: one f32 ring, the gaps and epoch changes inside it, and
/// the frontier. History is never pruned; ingest refuses before overwriting a
/// sample a queued request still needs.
pub(crate) struct History {
    ring: Vec<f32>,
    end: i64,
    floor: i64,
    seq: Sequence,
    epochs: Epochs,
    gaps: ArrayVec<SampleRange, MARKS>,
    marks: ArrayVec<(i64, Epochs), MARKS>,
    finished: bool,
}

impl History {
    /// `samples` is a multiple of [`SEGMENT`].
    pub(crate) fn new(samples: usize, origin: i64) -> Self {
        Self {
            ring: vec![0.0; samples],
            end: origin,
            floor: origin,
            seq: Sequence::default(),
            epochs: Epochs::default(),
            gaps: ArrayVec::new(),
            marks: ArrayVec::new(),
            finished: false,
        }
    }

    pub(crate) fn samples(&self) -> i64 {
        self.ring.len() as i64
    }

    pub(crate) fn end(&self) -> i64 {
        self.end
    }

    pub(crate) fn epochs(&self) -> Epochs {
        self.epochs
    }

    pub(crate) fn finished(&self) -> bool {
        self.finished
    }

    /// The lowest sample a request may still read.
    pub(crate) fn floor(&self) -> i64 {
        (self.end - self.samples()).max(self.floor)
    }

    /// Samples before `start` become unreadable, as a cold reset leaves them.
    pub(crate) fn retire_before(&mut self, start: i64) {
        self.floor = self.floor.max(start);
    }

    pub(crate) fn bytes(&self) -> usize {
        self.ring.capacity() * size_of::<f32>()
    }

    /// Takes `pcm` for `block`. `needed` is the lowest sample a queued request
    /// still reads; a block that would overwrite it is refused whole.
    pub(crate) fn ingest(
        &mut self,
        block: &CaptureBlock,
        pcm: &[f32],
        needed: i64,
    ) -> Result<SampleRange, RxFault> {
        let mut seq = self.seq;
        seq.accept(block.block_seq)?;
        if self.finished {
            return Err(RxFault::Stale);
        }
        if pcm.len() != block.frame_count as usize {
            return Err(RxFault::Capacity);
        }
        if block.epochs.loss < self.epochs.loss || block.epochs.mapping < self.epochs.mapping {
            return Err(RxFault::Stale);
        }
        let begin = block.sample_begin;
        let expected = match block.gap_before {
            Gap::None => Some(self.end),
            Gap::Known(n) => i64::try_from(n).ok().and_then(|n| self.end.checked_add(n)),
            Gap::Unknown { .. } => None,
        };
        if expected.is_some_and(|e| e != begin) || begin < self.end {
            return Err(RxFault::Discontinuous {
                expected: expected.unwrap_or(self.end),
                got: begin,
            });
        }
        let end = begin
            .checked_add(i64::from(block.frame_count))
            .ok_or(crate::boundary::ArithmeticFault::Overflow)?;
        if end - self.samples() > needed {
            return Err(RxFault::Capacity);
        }
        let changed = block.epochs != self.epochs;
        if (begin > self.end && self.gaps.is_full()) || (changed && self.marks.is_full()) {
            self.prune(end);
        }
        if begin > self.end {
            self.gaps
                .try_push(SampleRange::new(self.end, begin).unwrap())
                .map_err(|_| RxFault::Capacity)?;
        }
        if changed {
            self.marks
                .try_push((begin, block.epochs))
                .map_err(|_| RxFault::Capacity)?;
            self.epochs = block.epochs;
        }
        let n = self.samples();
        let mut at = begin.rem_euclid(n) as usize;
        let mut rest = pcm;
        while !rest.is_empty() {
            let count = rest.len().min(self.ring.len() - at);
            self.ring[at..at + count].copy_from_slice(&rest[..count]);
            rest = &rest[count..];
            at = 0;
        }
        self.end = end;
        self.seq = seq;
        Ok(SampleRange::new(begin, end).unwrap())
    }

    /// Gaps and epoch marks wholly below the ring serve no request again.
    fn prune(&mut self, end: i64) {
        let floor = end - self.samples();
        self.gaps.retain(|g| g.end() > floor);
        while self.marks.len() > 1 && self.marks[1].0 <= floor {
            self.marks.remove(0);
        }
    }

    pub(crate) fn finish(&mut self, final_sample: i64) -> Result<(), RxFault> {
        if final_sample != self.end {
            return Err(RxFault::Discontinuous {
                expected: self.end,
                got: final_sample,
            });
        }
        self.finished = true;
        Ok(())
    }

    /// The first part of `range` that capture never delivered: a gap, or what
    /// lies past the frontier.
    pub(crate) fn missing(&self, range: SampleRange) -> Option<SampleRange> {
        let gap = self.gaps.iter().find(|g| g.intersects(&range)).map(|g| {
            SampleRange::new(g.begin().max(range.begin()), g.end().min(range.end())).unwrap()
        });
        let late = (range.end() > self.end)
            .then(|| SampleRange::new(self.end.max(range.begin()), range.end()).unwrap());
        gap.or(late)
    }

    /// The epochs in force at sample `s`.
    pub(crate) fn epochs_at(&self, s: i64) -> Epochs {
        self.marks
            .iter()
            .rev()
            .find(|(at, _)| *at <= s)
            .map_or(Epochs::default(), |(_, e)| *e)
    }

    pub(crate) fn sample(&self, s: i64) -> f32 {
        self.ring[s.rem_euclid(self.samples()) as usize]
    }

    /// Copies `range`, held in the ring, to `out`.
    pub(crate) fn copy(&self, range: SampleRange, out: &mut [f32]) {
        let at = range.begin().rem_euclid(self.samples()) as usize;
        let n = out.len();
        let first = n.min(self.ring.len() - at);
        out[..first].copy_from_slice(&self.ring[at..at + first]);
        out[first..].copy_from_slice(&self.ring[..n - first]);
    }

    /// The contiguous ring pieces `range` occupies: two if it wraps.
    pub(crate) fn pieces(&self, range: SampleRange) -> u64 {
        let at = range.begin().rem_euclid(self.samples()) as usize;
        1 + u64::from(at + range.len() as usize > self.ring.len())
    }
}
