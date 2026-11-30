// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The SPSC transport (S1b design §3.1): order, refusal when full, reuse only
//! after acknowledgment, and a cross-thread run under the real wait.
use std::thread;

use hfmodem_s1b::{
    channel::{Record, channel, channel_at, halves, whole},
    pace,
    platform::{self, Waiter},
    worker::Block,
};

fn block(seq: u64) -> Block {
    Block {
        seq,
        entry_ns: -(seq as i64) * 3,
        publish_ns: i64::MAX - seq as i64,
    }
}

#[test]
fn wide_values_travel_as_halves() {
    for x in [
        0,
        1,
        u64::from(u32::MAX),
        1 << 32,
        u64::MAX,
        0x0123_4567_89ab_cdef,
    ] {
        let [lo, hi] = halves(x);
        assert_eq!(whole(lo, hi), x);
    }
    let mut words = [0u32; 6];
    block(7).encode(&mut words);
    assert_eq!(Block::decode(&words), block(7));
}

#[test]
fn records_arrive_in_order_across_many_wraps() {
    let (mut tx, mut rx) = channel::<Block>(4);
    let mut next = 0;
    for seq in 0..1000u64 {
        assert_eq!(tx.send(&block(seq)), Ok(seq));
        if seq % 3 == 2 {
            while let Some(b) = rx.recv() {
                assert_eq!(b, block(next));
                next += 1;
            }
        }
    }
    while let Some(b) = rx.recv() {
        assert_eq!(b, block(next));
        next += 1;
    }
    assert_eq!(next, 1000);
    assert_eq!((tx.refused(), tx.high_water()), (0, 3));
}

/// Across the u32 wrap a slot count that divides 2^32 keeps every cursor's
/// slot in step; three slots would land a record where the reader does not look.
#[test]
fn cursors_cross_the_u32_wrap_in_step() {
    let (mut tx, mut rx) = channel_at::<Block>(4, u32::MAX - 5);
    // Full rings straddle the wrap, so every slot holds an unread record there.
    for round in 0..10u64 {
        for i in 0..4 {
            tx.send(&block(round * 4 + i)).unwrap();
        }
        assert!(tx.send(&block(99)).is_err());
        for i in 0..4 {
            assert_eq!(rx.recv(), Some(block(round * 4 + i)));
        }
    }
}

#[test]
#[should_panic(expected = "a power of two")]
fn a_slot_count_that_is_not_a_power_of_two_is_refused() {
    let _ = channel::<Block>(3);
}

#[test]
fn a_full_channel_refuses_and_never_overwrites() {
    let (mut tx, mut rx) = channel::<Block>(2);
    tx.send(&block(0)).unwrap();
    tx.send(&block(1)).unwrap();
    assert!(tx.send(&block(2)).is_err());
    assert_eq!(tx.refused(), 1);
    // The slot frees only when the consumer acknowledges by receiving.
    assert_eq!(rx.recv(), Some(block(0)));
    tx.send(&block(3)).unwrap();
    assert!(tx.send(&block(4)).is_err());
    assert_eq!(rx.recv(), Some(block(1)));
    assert_eq!(rx.recv(), Some(block(3)));
    assert_eq!(rx.recv(), None);
    assert_eq!(tx.sent(), 3);
}

/// Publish, then wake; the consumer arms, rechecks, then waits. Every record
/// arrives and the consumer never sleeps past one.
#[test]
fn a_producer_thread_and_a_waiting_consumer_lose_nothing() {
    const N: u64 = 20_000;
    let (mut tx, mut rx) = channel::<Block>(16);
    let waiter = Waiter::new().unwrap();
    let wake = waiter.waker();
    let producer = thread::spawn(move || {
        let mut seq = 0;
        while seq < N {
            if tx.send(&block(seq)).is_ok() {
                seq += 1;
                wake.wake();
            } else {
                thread::yield_now();
            }
        }
    });
    let mut next = 0;
    while next < N {
        let deadline = platform::now_ns() + 5_000_000_000;
        assert!(
            pace::wait_for(&waiter, Some(deadline), platform::now_ns, || !rx.is_empty()),
            "stalled at {next}"
        );
        while let Some(b) = rx.recv() {
            assert_eq!(b, block(next));
            next += 1;
        }
    }
    producer.join().unwrap();
}
