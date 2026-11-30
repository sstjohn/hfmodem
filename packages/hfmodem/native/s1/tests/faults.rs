// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The fault classification's rules on small episodes (S1b design §4.1): the
//! same cases as perf/tests/test_s1_fixtures.py, replayed by the reader.
mod common;
use common::range;
use hfmodem_engine::boundary::*;
use hfmodem_s1::fixture::{
    Op, ScriptLine,
    faults::{FaultClassification, classify},
    s1b::{
        Classification, CompletionClass, FaultAction, FaultRow, Geometry, Ledger, Opportunity,
        RunEpoch,
    },
};
use serde_json::Value;

fn ns(sample: i64) -> i64 {
    sample * 1_000_000_000 / 48_000
}

/// Slot 1's S: 60,000 less 5 ms notice and 2 ms margin.
const S: i64 = 1_243_000_000;

fn request(ordinal: u32, end: i64, cutoff: i64, params: RxParams) -> Op {
    Op::Request(RxRequest {
        id: RequestId::new(1, ordinal),
        support: range(end - 128, end),
        valid: range(end - 128, end),
        release_sample: end,
        cutoff_sample: cutoff,
        common: Common {
            duration_s: 0.24,
            acquire_hop_s: 0.01,
            acquire_span_s: 0.5,
            frequencies: [Rational::integer(1400), Rational::integer(1600)],
        },
        params,
    })
}

/// A reset, then one read per entry of `params` on its own 128-sample block,
/// due at `cutoff`; `between` goes after the first read's line.
fn script(params: &[RxParams], cutoff: i64, between: Option<Op>) -> Vec<ScriptLine> {
    let mut ops = vec![(
        0,
        Op::Reset {
            connect_gen: 1,
            start: 0,
        },
    )];
    for (i, p) in params.iter().enumerate() {
        let end = 128 * (i as i64 + 1);
        ops.push((end, Op::Block { frames: 128 }));
        ops.push((end, request(i as u32, end, cutoff, p.clone())));
        if i == 0
            && let Some(op) = between.clone()
        {
            ops.push((end, op));
        }
    }
    ops.into_iter()
        .enumerate()
        .map(|(seq, (at_sample, op))| ScriptLine {
            seq: seq as u64,
            at_sample,
            op,
        })
        .collect()
}

fn opportunity(raster: i64, requests: Vec<RequestId>) -> Opportunity {
    let id = OpportunityId {
        session_id: 7,
        grid_epoch: 0,
        raster_index: raster,
        subslot: 0,
        direction: 0,
    };
    Opportunity {
        seq: raster as u64,
        opportunity_id: id,
        iss: false,
        regime: "clean".into(),
        epoch: RunEpoch {
            session_id: 7,
            config_gen: 1,
            authority_gen: 1,
            connect_gen: 1,
            grid_epoch: 0,
            capture_epochs: Epochs::default(),
            output_epochs: Epochs::default(),
        },
        classification: Classification::ProtocolOwed,
        classified_at_sample: 0,
        path_id: 0,
        geometry_id: Some(raster as u32),
        support_cutoff: None,
        default_capsule: Some(raster as u64),
        completion_class: if requests.is_empty() {
            CompletionClass::None
        } else {
            CompletionClass::Cs
        },
        required_requests: requests,
        prerequisite_ids: Vec::new(),
    }
}

/// Owed slots 1 and 2, slot 1 requiring read `ordinal`.
fn ledger(ordinal: u32) -> Ledger {
    let mut l = Ledger::default();
    for (raster, s) in [(1, S), (2, S + 1_250_000_000)] {
        let d = 60_000 * raster;
        l.geometry.insert(
            raster as u32,
            Geometry {
                id: raster as u32,
                capture_clock: ClockId(0),
                output_clock: ClockId(0),
                a_sample: d,
                d_sample: d,
                k_ns: ns(d),
                q_ns: s + 2_000_000,
                s_ns: s,
                u_ns: ns(d + 3),
                c_ns: ns(d + 3),
                sample_range: range(d, d + 3),
                key_lead_ns: 10_000_000,
                calibration_id: 0,
                uncertainty_ns: 0,
            },
        );
    }
    l.opportunities = vec![
        opportunity(1, vec![RequestId::new(1, ordinal)]),
        opportunity(2, Vec::new()),
    ];
    l
}

fn capture() -> SampleMap {
    SampleMap {
        clock: ClockId(0),
        epochs: Epochs::default(),
        origin_sample: 0,
        origin_ns: MonoNs(0),
        rate: Rational::integer(48_000),
        rate_interval: range(0, 200_000),
        uncertainty_ns: 0,
        quality: StampQuality::Qualified,
        valid: range(0, 200_000),
        calibration_id: 0,
    }
}

fn gap(block: i64) -> FaultRow {
    FaultRow {
        fault_id: 3,
        source_block_seq: block as u64,
        samples: range(128 * block, 128 * block + 128),
        action: FaultAction::Gap(Gap::Known(128)),
    }
}

fn delay(block: i64, ns: u64) -> FaultRow {
    FaultRow {
        fault_id: 2,
        source_block_seq: block as u64,
        samples: range(128 * block, 128 * block + 128),
        action: FaultAction::Delay { ns },
    }
}

fn run(script: &[ScriptLine], ordinal: u32, faults: &[FaultRow]) -> (Value, FaultClassification) {
    classify(
        script,
        &ledger(ordinal),
        faults,
        &capture(),
        Digest([0; 32]),
    )
    .unwrap()
}

fn causes(v: &Value) -> Vec<(u64, String)> {
    v["rows"][0]["causes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            (
                c["fault_id"].as_u64().unwrap(),
                c["cause"].as_str().unwrap().into(),
            )
        })
        .collect()
}

const CONTROL: RxParams = RxParams::Control { at_s: 0.0 };

#[test]
fn a_delayed_block_holds_back_the_blocks_behind_it() {
    // The row's read is on block 1; only block 0 is delayed, and block 1 waits for it.
    let s = script(&[CONTROL, CONTROL], 60_000, None);
    let (v, c) = run(&s, 1, &[delay(0, (S + 1 - ns(128)) as u64)]);
    assert_eq!(v["rows"][0]["requests"][0]["available_ns"], S + 1);
    assert_eq!(causes(&v), [(2, "late".into())]);
    assert_eq!(c.divergence.unwrap().raster_index, 1);
}

#[test]
fn delivery_exactly_at_t_is_late() {
    let s = script(&[CONTROL], 60_000, None);
    let (v, _) = run(&s, 0, &[delay(0, (S - ns(128)) as u64)]);
    assert_eq!(v["rows"][0]["requests"][0]["available_ns"], S);
    assert_eq!(causes(&v), [(2, "late".into())]);
}

#[test]
fn t_is_the_cutoff_when_it_comes_before_s() {
    // A fault case scripts a fault: here a gap the row's read does not reach.
    let (v, c) = run(&script(&[CONTROL, CONTROL], 59_000, None), 1, &[gap(0)]);
    assert_eq!(v["rows"][0]["requests"][0]["t_ns"], ns(59_000));
    assert!(ns(59_000) < S && c.divergence.is_none());
}

#[test]
fn a_gap_reaches_a_later_packet_read_through_memory() {
    let s = script(&[RxParams::Packet, RxParams::Packet], 60_000, None);
    let (v, c) = run(&s, 1, &[gap(0)]);
    assert_eq!(causes(&v), [(3, "memory".into())]);
    assert_eq!(c.reached[&3].len(), 1);
}

#[test]
fn a_reset_clears_packet_memory() {
    let reset = Op::Reset {
        connect_gen: 1,
        start: 128,
    };
    let s = script(&[RxParams::Packet, RxParams::Packet], 60_000, Some(reset));
    let (v, c) = run(&s, 1, &[gap(0)]);
    assert!(causes(&v).is_empty() && c.divergence.is_none());
}

#[test]
fn a_memory_clear_clears_packet_memory() {
    let s = script(
        &[RxParams::Packet, RxParams::Packet],
        60_000,
        Some(Op::ClearMemory),
    );
    let (v, c) = run(&s, 1, &[gap(0)]);
    assert!(causes(&v).is_empty() && c.divergence.is_none());
}
