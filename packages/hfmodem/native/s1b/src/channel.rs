// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Bounded single-producer, single-consumer channels of fixed records (S1b
//! design §3.1, schemas §3.1). Every payload cell is an atomic u32, wider
//! values travel as halves and floats as bit patterns, and the cursors are
//! native-width u32 with release/acquire order. Only the producer writes a
//! slot, and only once the consumer has acknowledged its previous record, so
//! no reader retries a torn read and nothing relies on a lock-free u64.
use std::{
    marker::PhantomData,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
};

/// The most words one record takes.
pub const MAX_WORDS: usize = 32;

/// A fixed record of `WORDS` u32 words.
pub trait Record: Copy {
    const WORDS: usize;
    fn encode(&self, out: &mut [u32]);
    fn decode(words: &[u32]) -> Self;
}

pub fn halves(x: u64) -> [u32; 2] {
    [x as u32, (x >> 32) as u32]
}

pub fn whole(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

struct Ring {
    cells: Box<[AtomicU32]>,
    slots: u32,
    /// Records published, wrapping; written by the producer.
    published: AtomicU32,
    /// Records acknowledged, wrapping; written by the consumer.
    acknowledged: AtomicU32,
}

/// The channel was full: the record is refused, never overwritten.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Full;

pub struct Sender<R> {
    ring: Arc<Ring>,
    head: u32,
    sent: u64,
    refused: u64,
    high_water: u32,
    _r: PhantomData<R>,
}

pub struct Receiver<R> {
    ring: Arc<Ring>,
    tail: u32,
    _r: PhantomData<R>,
}

/// A channel of `slots` records. Cursor distance never exceeds `slots`, under
/// half the u32 range, so wrapping cursors stay unambiguous for any run. Slots
/// are a power of two, so a cursor's slot stays in step across the u32 wrap.
pub fn channel<R: Record>(slots: u32) -> (Sender<R>, Receiver<R>) {
    channel_at(slots, 0)
}

/// As [`channel`], with both cursors starting at `cursor`: a long run's
/// cursors pass the wrap, and this starts one beside it.
pub fn channel_at<R: Record>(slots: u32, cursor: u32) -> (Sender<R>, Receiver<R>) {
    assert!(R::WORDS <= MAX_WORDS, "a record of {} words", R::WORDS);
    assert!(
        slots.is_power_of_two() && slots <= 1 << 30,
        "{slots} slots: a power of two up to 2^30"
    );
    let ring = Arc::new(Ring {
        cells: (0..slots as usize * R::WORDS)
            .map(|_| AtomicU32::new(0))
            .collect(),
        slots,
        published: AtomicU32::new(cursor),
        acknowledged: AtomicU32::new(cursor),
    });
    (
        Sender {
            ring: Arc::clone(&ring),
            head: cursor,
            sent: 0,
            refused: 0,
            high_water: 0,
            _r: PhantomData,
        },
        Receiver {
            ring,
            tail: cursor,
            _r: PhantomData,
        },
    )
}

impl Ring {
    fn slot(&self, cursor: u32, words: usize) -> &[AtomicU32] {
        let i = (cursor % self.slots) as usize * words;
        &self.cells[i..i + words]
    }
}

impl<R: Record> Sender<R> {
    /// Publishes `r`, or refuses it when every slot awaits acknowledgment.
    pub fn send(&mut self, r: &R) -> Result<u64, Full> {
        let outstanding = self
            .head
            .wrapping_sub(self.ring.acknowledged.load(Ordering::Acquire));
        if outstanding == self.ring.slots {
            self.refused += 1;
            return Err(Full);
        }
        let mut words = [0u32; MAX_WORDS];
        r.encode(&mut words[..R::WORDS]);
        for (cell, w) in self.ring.slot(self.head, R::WORDS).iter().zip(words) {
            cell.store(w, Ordering::Relaxed);
        }
        self.head = self.head.wrapping_add(1);
        self.ring.published.store(self.head, Ordering::Release);
        self.high_water = self.high_water.max(outstanding + 1);
        self.sent += 1;
        Ok(self.sent - 1)
    }

    pub fn sent(&self) -> u64 {
        self.sent
    }

    pub fn refused(&self) -> u64 {
        self.refused
    }

    pub fn high_water(&self) -> u32 {
        self.high_water
    }
}

impl<R: Record> Receiver<R> {
    /// The oldest record, acknowledged once copied out, so its slot may be reused.
    pub fn recv(&mut self) -> Option<R> {
        if self.ring.published.load(Ordering::Acquire) == self.tail {
            return None;
        }
        let mut words = [0u32; MAX_WORDS];
        for (w, cell) in words.iter_mut().zip(self.ring.slot(self.tail, R::WORDS)) {
            *w = cell.load(Ordering::Relaxed);
        }
        self.tail = self.tail.wrapping_add(1);
        self.ring.acknowledged.store(self.tail, Ordering::Release);
        Some(R::decode(&words[..R::WORDS]))
    }

    pub fn is_empty(&self) -> bool {
        self.ring.published.load(Ordering::Acquire) == self.tail
    }
}
