// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The engine's real-time allocations (S1b design §2.3, B3a): what each
//! metered call allocates, against the committed inventory.

mod common;

use std::{collections::BTreeMap, env, fs, path::Path};

use common::{Rng, range};
use hfmodem_engine::{
    boundary::*,
    p1::{Arithmetic, Config, P1Rx, Tones, UnitPolicy},
    receive::spectral::FftCache,
};
use hfmodem_s1::{
    harness,
    meter::{self, Allocations, Counting},
    outputs::{Bounded, Digester},
    sites,
};
use serde_json::Value;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Both oscillator periods, the Hann residue and the 4096 segment divide it,
/// so a read moved by it reads the same identity at new coordinates.
const PERIOD: i64 = 61_440;

fn receiver() -> P1Rx {
    let config = Config {
        history_samples: 200_704,
        hann_cache_blocks: Config::HANN_CACHE_BLOCKS,
        slots: 8,
        arithmetic: Arithmetic::Scalar,
        tones: Tones::Stream,
        start: 0,
        connect_gen: 1,
        rebuild: false,
        trials: false,
        unit_policy: Some(UnitPolicy::FIXED_KIND_K_V2),
    };
    P1Rx::new(config, Digester::new(Bounded::none())).unwrap()
}

/// Noise for one [`PERIOD`].
fn noise() -> Vec<f32> {
    let mut rng = Rng(7);
    (0..PERIOD)
        .map(|_| ((rng.next() >> 52) as i16 - 2048) as f32 / 32768.0)
        .collect()
}

/// `period` repeated, ingested in 128-frame blocks.
fn ingest(rx: &mut P1Rx, period: &[f32], from: i64, to: i64) {
    for begin in (from..to).step_by(128) {
        let block = CaptureBlock {
            block_seq: (begin / 128) as u64,
            stream: StreamId(0),
            sample_begin: begin,
            frame_count: 128,
            source_channels: 1,
            channel: 0,
            format: SampleFormat::F32,
            adc_begin_ns: None,
            adc_end_ns: None,
            capture_uncertainty_ns: None,
            stamp_quality: StampQuality::Unknown,
            callback_entry_ns: MonoNs(0),
            delivery_publish_ns: MonoNs(0),
            epochs: Epochs::default(),
            gap_before: Gap::None,
            status: 0,
        };
        let at = begin.rem_euclid(PERIOD) as usize;
        rx.ingest(&block, &period[at..at + 128]).unwrap();
    }
}

fn request(ordinal: u32, support: SampleRange, params: RxParams) -> RxRequest {
    RxRequest {
        id: RequestId::new(1, ordinal),
        support,
        valid: support,
        release_sample: support.end(),
        cutoff_sample: support.end() + 96_000,
        common: Common {
            duration_s: 0.12,
            acquire_hop_s: 0.00125,
            acquire_span_s: 0.139,
            frequencies: [Rational::integer(1400), Rational::integer(1600)],
        },
        params,
    }
}

fn verdict(rx: &mut P1Rx, req: &RxRequest) -> RxVerdict {
    rx.submit(req).unwrap();
    loop {
        match rx.step().unwrap() {
            StepOutcome::Verdict(v) => return v,
            StepOutcome::Yielded => {}
            other => panic!("{other:?}"),
        }
    }
}

/// The kinds whose reads use no FFT: a transform's plans and tables are
/// built again past the live cache limits, which B3a leaves counted (§2.3).
fn kinds() -> [RxParams; 4] {
    [
        RxParams::Packet,
        RxParams::Control { at_s: 0.1 },
        RxParams::Profile,
        RxParams::Grid {
            since_tx: 0,
            positions_s: Default::default(),
            threshold: 3.0,
        },
    ]
}

/// One round of reads over `[from, from + 48000)`, each released and cancelled.
fn round(rx: &mut P1Rx, ordinal: &mut u32, from: i64) {
    for params in kinds() {
        let req = request(*ordinal, range(from, from + 48_000), params);
        *ordinal += 1;
        let v = verdict(rx, &req);
        assert_eq!(v.status, RxStatus::Complete);
        rx.release(v.outputs);
        rx.cancel(req.id).unwrap();
    }
}

#[test]
fn a_read_shaped_like_an_earlier_one_allocates_nothing() {
    let mut rx = receiver();
    let period = noise();
    ingest(&mut rx, &period, 0, 2 * PERIOD);
    let mut ordinal = 0;
    round(&mut rx, &mut ordinal, 8_192);
    let before = meter::thread_allocations();
    round(&mut rx, &mut ordinal, 8_192 + PERIOD);
    ingest(&mut rx, &period, 2 * PERIOD, 3 * PERIOD);
    round(&mut rx, &mut ordinal, 8_192 + 2 * PERIOD);
    assert_eq!(
        meter::thread_allocations().since(before),
        Allocations::default()
    );
}

/// Packet reads that add their softs to memory, each committed: once the
/// lanes hold their copies and evict, a read and its commit allocate nothing.
#[test]
fn reads_that_grow_packet_memory_reach_a_steady_state() {
    let mut rx = receiver();
    let period = noise();
    ingest(&mut rx, &period, 0, PERIOD);
    let read = |rx: &mut P1Rx, ordinal: u32| {
        let req = request(ordinal, range(8_192, 56_192), RxParams::Packet);
        let v = verdict(rx, &req);
        assert_eq!(v.status, RxStatus::Complete);
        rx.release(v.outputs);
        rx.commit(req.id).unwrap();
    };
    for ordinal in 0..8 {
        read(&mut rx, ordinal);
    }
    let copies = |rx: &P1Rx| {
        rx.state()
            .memory
            .lanes
            .iter()
            .map(|l| l.copies.len())
            .sum::<usize>()
    };
    assert!(copies(&rx) > 0, "the reads added nothing to memory");
    let before = meter::thread_allocations();
    for ordinal in 8..16 {
        read(&mut rx, ordinal);
    }
    assert_eq!(
        meter::thread_allocations().since(before),
        Allocations::default()
    );
    assert!(rx.state().memory_version >= 16);
}

/// A commit and a clear while a packet read's snapshot holds the live
/// memory install spare version stores (S1b design §2.1): no allocation,
/// and the read proposes against the memory it began with.
#[test]
fn memory_changes_beside_a_held_snapshot_allocate_nothing() {
    let mut rx = receiver();
    let period = noise();
    ingest(&mut rx, &period, 0, 2 * PERIOD);
    let first = request(0, range(8_192, 56_192), RxParams::Packet);
    verdict(&mut rx, &first);
    let second = request(1, range(8_192 + PERIOD, 56_192 + PERIOD), RxParams::Packet);
    rx.submit(&second).unwrap();
    assert_eq!(rx.step().unwrap(), StepOutcome::Yielded);
    let before = meter::thread_allocations();
    rx.commit(first.id).unwrap();
    rx.clear_memory().unwrap();
    rx.clear_memory().unwrap();
    assert_eq!(
        meter::thread_allocations().since(before),
        Allocations::default()
    );
    let v = loop {
        match rx.step().unwrap() {
            StepOutcome::Verdict(v) => break v,
            StepOutcome::Yielded => {}
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(v.status, RxStatus::Complete);
    assert_eq!(rx.commit(second.id), Err(RxFault::Stale));
}

fn inventory() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/allocations/b3a.json");
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// Each fixture's shared and rebuilt passes allocate exactly what the
/// inventory measured, call by call and kind by kind: a new site, or one
/// gone, changes a count.
#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn the_fixtures_allocate_what_the_inventory_measured() {
    let root = env::var_os("HFMODEM_S1_FIXTURES").expect("HFMODEM_S1_FIXTURES must be set");
    let data = env::var_os("HFMODEM_S1_DATA").expect("HFMODEM_S1_DATA must be set");
    let v = inventory();
    assert_eq!(v["schema"], "hfmodem-s1b-allocation-inventory-v1");
    assert_eq!(v["unit_policy"]["id"], UnitPolicy::FIXED_KIND_K_V2.id);
    let mut seen = BTreeMap::new();
    for entry in fs::read_dir(root).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        // S1b fixtures share the root; the inventory measured the S1a ones.
        let manifest: Value =
            serde_json::from_slice(&fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        if manifest["kind"] != "s1a" {
            continue;
        }
        let l = harness::load(&dir, Path::new(&data)).unwrap();
        for (mode, rebuild) in [("shared", false), ("rebuilt", true)] {
            // The inventory measured each pass from forgotten FFT plans.
            FftCache.forget();
            let s = harness::session(
                &l,
                rebuild,
                false,
                harness::SEGMENT_CAPACITY,
                false,
                Some(UnitPolicy::FIXED_KIND_K_V2),
            )
            .unwrap();
            let pass = format!("{}/{mode}", harness::role(&l));
            assert_eq!(
                sites::tally_json(&sites::tally(&s)),
                v["passes"][&pass],
                "{pass}"
            );
            seen.insert(pass, ());
        }
    }
    assert_eq!(seen.len(), v["passes"].as_object().unwrap().len());
}

/// A read's state lives in the driver's frame, and storage carried by value
/// through it is copied on every move, so the frame stays small.
#[test]
fn the_driver_frame_stays_small() {
    let bytes = receiver().storage().driver;
    eprintln!("driver frame {bytes} bytes");
    assert!(bytes <= 64 * 1024, "{bytes}");
}
