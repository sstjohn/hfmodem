// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Ready-set steps, facts and the publication ring (S1b design §3.2).
use hfmodem_engine::boundary::*;
use hfmodem_s1::{bounds::Remaining, fixture::s1b::steps};
use hfmodem_s1b::ready::{self, Fact, Handle, READY_SET_K, ReadFacts, ReadySet, Reason, SetRing};

/// The structure the ⌈units ÷ k⌉ rule needs: exactly k a step but the last.
#[test]
fn every_ready_set_step_runs_k_units_but_the_one_that_ends_the_job() {
    for units in 1..=ready::PUBLISH_UNITS_MAX {
        let mut left = units;
        let mut polls = Vec::new();
        loop {
            let (n, ended) = ready::step(READY_SET_K, || {
                left -= 1;
                left == 0
            });
            polls.push(n);
            if ended {
                break;
            }
        }
        let k = READY_SET_K.get();
        assert_eq!(polls.len() as u64, steps(units, k), "{units} units");
        assert!(polls[..polls.len() - 1].iter().all(|&n| n == k));
        assert!(*polls.last().unwrap() <= k);
        assert_eq!(polls.iter().map(|&n| u64::from(n)).sum::<u64>(), units);
    }
}

fn row(decision: &[u8; 32]) -> PlanRow {
    PlanRow {
        plan_id: 1,
        opportunity_id: OpportunityId {
            session_id: 9,
            grid_epoch: 0,
            raster_index: 4,
            subslot: 0,
            direction: 0,
        },
        path_id: 0,
        predicate: 0,
        required_request: RequestId::new(1, 3),
        required_decision: Digest(*decision),
        waveform: WaveformId(Digest([0; 32])),
        frames: 0,
        transition_id: 0,
        credit_delta: 0,
        next_default: 0,
    }
}

fn read() -> ReadFacts {
    ReadFacts {
        id: RequestId::new(1, 3),
        status: RxStatus::Complete,
        decision: Digest([7; 32]),
        outputs: OutputsRef {
            slot: 2,
            generation: 5,
        },
        start_ns: 1_000,
        end_ns: 5_000,
        start: Remaining::Bounded {
            cpu_ns: 3_000,
            dispatch_ns: 500,
        },
        overrun: false,
        gap: false,
    }
}

#[test]
fn a_fact_reports_the_first_failure_in_schema_order() {
    let r = row(&[7; 32]);
    let reason = |f: &dyn Fn(&mut ReadFacts), t: i64, connect: u32| {
        let mut x = read();
        f(&mut x);
        ready::fact(&r, t, &x, connect).reason
    };
    assert_eq!(reason(&|_| {}, 10_000, 1), Reason::Eligible);
    assert_eq!(
        reason(
            &|x| x.status = RxStatus::Incomplete {
                missing: SampleRange::new(0, 1).unwrap()
            },
            0,
            9
        ),
        Reason::IncompleteSupport
    );
    assert_eq!(
        reason(&|x| x.status = RxStatus::Cancelled, 0, 9),
        Reason::Cancelled
    );
    assert_eq!(reason(&|_| {}, 0, 2), Reason::StaleConnect);
    assert_eq!(
        reason(&|x| x.status = RxStatus::Stale, 0, 1),
        Reason::StaleEpoch
    );
    assert_eq!(reason(&|x| x.gap = true, 0, 1), Reason::Gap);
    assert_eq!(
        reason(&|x| x.start = Remaining::Missing, 0, 1),
        Reason::MissingBound
    );
    // Start plus the frozen remaining work misses T by a nanosecond.
    assert_eq!(reason(&|_| {}, 4_499, 1), Reason::InsufficientStartBudget);
    assert_eq!(
        reason(&|x| x.overrun = true, 10_000, 1),
        Reason::InsufficientStartBudget
    );
    assert_eq!(
        reason(&|x| x.end_ns = 4_600, 4_599, 1),
        Reason::LateCompletion
    );
    let other = row(&[8; 32]);
    assert_eq!(
        ready::fact(&other, 10_000, &read(), 1).reason,
        Reason::DecisionMismatch
    );
}

fn set(n: usize) -> ReadySet {
    let mut facts = arrayvec::ArrayVec::new();
    for i in 0..n {
        facts.push(Fact {
            request: RequestId::new(2, i as u32),
            decision: Digest([i as u8; 32]),
            outputs: OutputsRef {
                slot: i as u32,
                generation: 3,
            },
            process_end_ns: -(i as i64),
            reason: if i % 2 == 0 {
                Reason::Eligible
            } else {
                Reason::LateCompletion
            },
        });
    }
    ReadySet {
        opportunity: OpportunityId {
            session_id: u128::MAX - 5,
            grid_epoch: 2,
            raster_index: -7,
            subslot: 1,
            direction: 2,
        },
        path_id: 4,
        through_control_seq: u64::MAX - 1,
        facts,
    }
}

#[test]
fn a_set_reads_back_by_its_handle_until_acknowledged_and_claimed_again() {
    let ring = SetRing::new(2);
    let a = ring.claim().unwrap();
    let b = ring.claim().unwrap();
    assert_eq!(ring.claim(), None, "full is Capacity, never an overwrite");
    let s = set(PLAN_ROWS_MAX);
    ring.write_header(a, &s);
    for (i, f) in s.facts.iter().enumerate() {
        ring.write_fact(a, i, f);
    }
    let h = ring.publish(a);
    assert_eq!(ring.read(h), Some(s));
    // A stale or foreign generation names nothing.
    assert_eq!(
        ring.read(Handle {
            generation: h.generation + 1,
            ..h
        }),
        None
    );
    ring.acknowledge(a);
    assert_eq!(ring.claim(), Some(a));
    let s = set(0);
    ring.write_header(a, &s);
    let h2 = ring.publish(a);
    assert_eq!(h2.generation, h.generation + 1);
    assert_eq!(ring.read(h), None);
    assert_eq!(ring.read(h2), Some(s));
    let _ = b;
}
