// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The paired meters' records (S1b design §3.2, §5.1): each segment's thread
//! CPU beside its host-time span, each ready transition and dispatch, each
//! capture delivery and witness receipt. Producers send them over their own
//! trace channels to the collection thread; a full channel drops the record
//! and invalidates the evidence, never blocks the sender.
use crate::channel::{Record, halves, whole};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    /// `job`, `a` ready since, `b` dispatched at, `c` cause, `d` the
    /// dispatcher's CPU since the previous segment returned.
    Ready,
    /// `job`, `a` enter, `b` return, `c` thread CPU, `d` driver polls.
    Segment,
    /// `job` block sequence, `a` due, `b` callback entry, `c` publication.
    Arrival,
    /// `job` publication sequence, `a` published by, `b` drained at, `c` slot, `d` generation.
    Witness,
}

const TAGS: [Tag; 4] = [Tag::Ready, Tag::Segment, Tag::Arrival, Tag::Witness];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trace {
    pub tag: Tag,
    pub job: u32,
    pub a: i64,
    pub b: i64,
    pub c: u64,
    pub d: u64,
}

impl Record for Trace {
    const WORDS: usize = 10;

    fn encode(&self, out: &mut [u32]) {
        out[0] = self.tag as u32;
        out[1] = self.job;
        out[2..4].copy_from_slice(&halves(self.a as u64));
        out[4..6].copy_from_slice(&halves(self.b as u64));
        out[6..8].copy_from_slice(&halves(self.c));
        out[8..10].copy_from_slice(&halves(self.d));
    }

    fn decode(w: &[u32]) -> Self {
        Self {
            tag: TAGS[w[0] as usize],
            job: w[1],
            a: whole(w[2], w[3]) as i64,
            b: whole(w[4], w[5]) as i64,
            c: whole(w[6], w[7]),
            d: whole(w[8], w[9]),
        }
    }
}
