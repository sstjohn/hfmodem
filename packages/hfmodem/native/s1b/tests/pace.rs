// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Host pacing on synthetic clocks (S1b design §3.1): absolute dues from
//! integer rational maps, late wakes logged as they happened, faults applied
//! without moving nominal instants, and every publish/arm ordering of the
//! wait protocol.
use std::cell::Cell;

use hfmodem_engine::boundary::{
    ClockId, Epochs, Gap, MonoNs, Rational, SampleMap, SampleRange, StampQuality,
};
use hfmodem_s1::fixture::s1b::{Calibration, FaultAction, FaultRow};
use hfmodem_s1b::{
    pace::{self, Wait},
    platform::{self, Waiter, Wake},
};

fn map(origin_ns: i64) -> SampleMap {
    let valid = SampleRange::new(0, 1 << 30).unwrap();
    SampleMap {
        clock: ClockId(1),
        epochs: Epochs::default(),
        origin_sample: 0,
        origin_ns: MonoNs(origin_ns),
        rate: Rational::integer(48_000),
        rate_interval: valid,
        uncertainty_ns: 0,
        quality: StampQuality::Qualified,
        valid,
        calibration_id: 0,
    }
}

fn blocks(n: usize) -> Vec<(i64, u32)> {
    (0..n).map(|i| (i as i64 * 128, 128)).collect()
}

#[test]
fn each_block_is_due_at_its_mapped_end_never_by_accumulated_steps() {
    let s = pace::schedule(&map(5_000), &blocks(3000), &[]).unwrap();
    for d in &s {
        let end = d.begin + 128;
        // Floor of end * 1e9 / 48000 from the origin, exactly.
        assert_eq!(
            d.capture_ns,
            5_000 + (end * 1_000_000_000).div_euclid(48_000)
        );
        assert_eq!(d.due_ns, d.capture_ns);
    }
    // 128 samples are 2,666,666.67 ns: an accumulated step would drift.
    assert_eq!(s[2999].capture_ns - 5_000, 8_000_000_000);
}

#[test]
fn activation_adds_the_origin_with_checked_arithmetic() {
    let c = Calibration {
        id: 3,
        host_clock: ClockId(2),
        capture_map: map(1_000),
        output_map: map(-2_000),
        output_notice_ns: 5_000_000,
        execution_margin_ns: 2_000_000,
    };
    let (capture, output) = pace::activate(&c, 10_000).unwrap();
    assert_eq!((capture.origin_ns.0, output.origin_ns.0), (11_000, 8_000));
    assert!(pace::activate(&c, i64::MAX).is_err());
}

#[test]
fn a_late_wake_delivers_every_due_block_at_its_own_instant() {
    let s = pace::schedule(&map(0), &blocks(10), &[]).unwrap();
    assert_eq!(pace::due_by(&s, 0, s[0].due_ns - 1), 0..0);
    assert_eq!(pace::due_by(&s, 0, s[0].due_ns), 0..1);
    // Woken late, past four dues: all four now, one batch, nominal times kept.
    let late = s[4].due_ns + 1;
    assert_eq!(pace::due_by(&s, 1, late), 1..5);
    assert_eq!(pace::due_by(&s, 5, late), 5..5);
    assert_eq!(pace::due_by(&s, 9, i64::MAX), 9..10);
}

#[test]
fn a_delay_holds_back_the_blocks_behind_it_and_a_gap_reports_on_the_next() {
    let faults = [
        FaultRow {
            fault_id: 1,
            source_block_seq: 2,
            samples: SampleRange::new(256, 384).unwrap(),
            action: FaultAction::Delay { ns: 10_000_000 },
        },
        FaultRow {
            fault_id: 2,
            source_block_seq: 5,
            samples: SampleRange::new(640, 768).unwrap(),
            action: FaultAction::Gap(Gap::Known(128)),
        },
    ];
    let clean = pace::schedule(&map(0), &blocks(8), &[]).unwrap();
    let s = pace::schedule(&map(0), &blocks(8), &faults).unwrap();
    for (a, b) in clean.iter().zip(&s) {
        assert_eq!(
            (a.begin, a.frames, a.capture_ns),
            (b.begin, b.frames, b.capture_ns)
        );
    }
    assert_eq!(s[2].due_ns, clean[2].due_ns + 10_000_000);
    // In block order: the next ones wait for it, without a later deadline of their own.
    assert_eq!(s[3].due_ns, s[2].due_ns);
    assert_eq!(s[4].due_ns, s[2].due_ns);
    assert!(s[5].lost && !s[4].lost && !s[6].lost);
    assert_eq!(s[6].gap_before, Gap::Known(128));
    assert_eq!(s[7].gap_before, Gap::None);
    let unknown = [FaultRow {
        action: FaultAction::Gap(Gap::Unknown {
            uncertainty_samples: 1,
        }),
        ..faults[1]
    }];
    assert!(pace::schedule(&map(0), &blocks(8), &unknown).is_err());
}

/// A wake that a producer's signal posts: pending until taken.
struct Fake {
    pending: Cell<bool>,
}

impl Wait for Fake {
    fn arm(&self) {
        self.pending.set(false);
    }
    fn wait(&self, _: Option<i64>) -> Wake {
        assert!(self.pending.replace(false), "slept with nothing pending");
        Wake::Woken
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    Publish,
    Signal,
    Arm,
    Recheck,
    Wait,
}

/// Every interleaving of the producer's two steps into the consumer's three.
fn interleavings(producer: [Step; 2], consumer: [Step; 3]) -> Vec<Vec<Step>> {
    let mut out = Vec::new();
    for a in 0..=3 {
        for b in a..=3 {
            let mut v = consumer.to_vec();
            v.insert(b, producer[1]);
            v.insert(a, producer[0]);
            out.push(v);
        }
    }
    out
}

/// Whether the consumer blocks for good: it reached its wait with nothing
/// pending, nothing seen, and the producer already done.
fn loses_a_wake(order: &[Step]) -> bool {
    let (mut published, mut pending, mut seen) = (false, false, false);
    for (i, s) in order.iter().enumerate() {
        match s {
            Step::Publish => published = true,
            Step::Signal => pending = true,
            Step::Arm => pending = false,
            Step::Recheck => seen |= published,
            Step::Wait => {
                let producer_done = !order[i + 1..]
                    .iter()
                    .any(|s| matches!(s, Step::Publish | Step::Signal));
                if !seen && !pending && producer_done {
                    return true;
                }
                pending = false;
            }
        }
    }
    false
}

#[test]
fn arm_then_recheck_then_wait_loses_no_wake_in_any_ordering() {
    let right = interleavings(
        [Step::Publish, Step::Signal],
        [Step::Arm, Step::Recheck, Step::Wait],
    );
    assert_eq!(right.len(), 10);
    assert!(right.iter().all(|o| !loses_a_wake(o)), "{right:?}");
    // The two misorderings each lose one: the check proves something.
    let late_arm = interleavings(
        [Step::Publish, Step::Signal],
        [Step::Recheck, Step::Arm, Step::Wait],
    );
    assert!(late_arm.iter().any(|o| loses_a_wake(o)));
    let early_signal = interleavings(
        [Step::Signal, Step::Publish],
        [Step::Arm, Step::Recheck, Step::Wait],
    );
    assert!(early_signal.iter().any(|o| loses_a_wake(o)));
}

#[test]
fn wait_for_returns_once_ready_and_coalesced_wakes_wake_once() {
    let w = Fake {
        pending: Cell::new(true),
    };
    let items = Cell::new(0);
    // Three publications, three signals, before the consumer looks: the
    // pending wake is taken by the arm and the recheck sees all three.
    items.set(3);
    assert!(pace::wait_for(&w, None, || 0, || items.get() > 0));
    // Nothing ready and a deadline passed: no wait at all.
    items.set(0);
    let now = Cell::new(10);
    assert!(!pace::wait_for(
        &w,
        Some(10),
        || now.get(),
        || items.get() > 0
    ));
}

#[test]
fn a_real_deadline_never_wakes_early_and_a_real_wake_is_kept_until_taken() {
    let w = Waiter::new().unwrap();
    for lead in [0, 1_000, 200_000, 2_000_000] {
        let deadline = platform::now_ns() + lead;
        assert_eq!(w.wait(Some(deadline)), Wake::Deadline);
        assert!(platform::now_ns() >= deadline);
    }
    // A wake before the wait begins is not lost.
    w.waker().wake();
    w.waker().wake();
    let far = platform::now_ns() + 60_000_000_000;
    assert_eq!(w.wait(Some(far)), Wake::Woken);
    // Both wakes coalesced: the arm finds nothing left.
    w.arm();
    let soon = platform::now_ns() + 1_000_000;
    assert_eq!(w.wait(Some(soon)), Wake::Deadline);
}

#[test]
fn the_clock_after_a_store_is_the_host_clock() {
    let a = platform::now_ns();
    let b = platform::clock_after_stores();
    assert!(b >= a);
    assert!(platform::now_ns() >= b);
}
