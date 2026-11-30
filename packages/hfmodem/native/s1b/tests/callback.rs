// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The callback thread's refusals (S1b design §3.1): a full channel never
//! blocks it, and every refusal is counted where the run can see it.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use hfmodem_engine::boundary::Gap;
use hfmodem_s1b::{
    callback::Callback,
    channel::channel,
    pace::Due,
    platform::{Waiter, Wake},
    ready::{SetRing, Witness},
    trace::Trace,
    worker::Block,
};

fn due(seq: u64) -> Due {
    Due {
        seq,
        begin: seq as i64 * 128,
        frames: 128,
        capture_ns: 0,
        due_ns: 0,
        lost: false,
        gap_before: Gap::None,
    }
}

struct Ran {
    capture_refused: u64,
    shared: u64,
    trace_dropped: u64,
    worker_woken: bool,
}

/// Three blocks all due at once into channels of `capture` and `trace` slots.
fn run(capture: u32, trace: u32) -> Ran {
    let schedule: Vec<Due> = (0..3).map(due).collect();
    let (waiter, worker) = (Waiter::new().unwrap(), Waiter::new().unwrap());
    let (mut capture_tx, _capture_rx) = channel::<Block>(capture);
    let (_witness_tx, mut witness_rx) = channel::<Witness>(1);
    let (mut trace_tx, _trace_rx) = channel::<Trace>(trace);
    let ring = SetRing::new(1);
    // The worker is already done, so one pass delivers what is due and returns.
    let (stop, refused) = (AtomicBool::new(true), AtomicU64::new(0));
    let report = Callback {
        schedule: &schedule,
        waiter: &waiter,
        worker: &worker.waker(),
        capture: &mut capture_tx,
        witness: &mut witness_rx,
        ring: &ring,
        trace: &mut trace_tx,
        stop: &stop,
        refused: &refused,
        parked: &AtomicBool::new(false),
    }
    .run(Vec::new());
    Ran {
        capture_refused: report.refused,
        shared: refused.load(Ordering::Acquire),
        trace_dropped: report.trace_dropped,
        worker_woken: worker.wait(Some(0)) == Wake::Woken,
    }
}

#[test]
fn a_refused_capture_block_reaches_the_worker() {
    let r = run(2, 16);
    assert_eq!((r.capture_refused, r.shared), (1, 1));
    assert!(r.worker_woken);
}

#[test]
fn trace_records_the_callback_drops_are_counted() {
    let r = run(4, 2);
    assert_eq!((r.capture_refused, r.trace_dropped), (0, 1));
}

#[test]
fn a_callback_trace_drop_fails_the_semantic_result() {
    let r = run(4, 2);
    let episode = |prepare: u64, callback: u64| {
        serde_json::json!({"mismatches": [], "capture": {"refused": 0},
            "sets": {"capacity": []},
            "trace": {"dropped": prepare + callback, "witnesses_dropped": 0}})
    };
    assert!(!hfmodem_s1b::runner::semantic_failure(&episode(0, 0)));
    assert!(hfmodem_s1b::runner::semantic_failure(&episode(
        0,
        r.trace_dropped
    )));
}
