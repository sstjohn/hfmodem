// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use std::cell::Cell;
use std::collections::BTreeSet;

use arrayvec::ArrayVec;

use super::banks::{HannArena, HannWork, StreamTones, ToneScratch};
use super::history::History;
use super::*;
use crate::boundary::{
    Common, Epochs, Gap, MemoryOp, ObservationKind, Rational, RxParams, StampQuality, StreamId,
    TRIAL_CRC, TRIAL_DEDUP,
};
use crate::receive::p1_hann::{self, HannBank};
use crate::receive::p1_tones::{MarkSpace, Readout, StreamPair, ToneBank};
use crate::receive::{
    p1_acquire, p1_connect, p1_control, p1_decision, p1_grid, p1_packet, p1_rolling,
    spectral::FftCache,
};

struct Zero;

impl OutputDigests for Zero {
    async fn digests(&mut self, outputs: Option<&RxOutputs>, _: TrialRows) -> Digests {
        let tag = Digest([u8::from(outputs.is_some()); 32]);
        Digests {
            decision: tag,
            bits: tag,
            trials: Digest([0; 32]),
        }
    }
}

fn audio(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (s >> 8) as f32 / 8388608.0 - 1.0;
            0.6 * (i as f32 * 0.05).sin() + 0.3 * noise
        })
        .collect()
}

/// A 100 Bd FSK rendering of CS1 (0x4d5, LSB first, 1 on 1400 Hz) at `at`.
fn with_cs(mut samples: Vec<f32>, at: usize) -> Vec<f32> {
    for bit in 0..12 {
        let f = if (0x4d5 >> bit) & 1 == 1 {
            1400.0
        } else {
            1600.0
        };
        for n in 0..480 {
            let i = at + bit * 480 + n;
            samples[i] = 0.1 * samples[i] + (std::f32::consts::TAU * f * i as f32 / 48000.0).sin();
        }
    }
    samples
}

fn range(begin: i64, end: i64) -> SampleRange {
    SampleRange::new(begin, end).unwrap()
}

fn block(seq: u64, begin: i64, n: usize, gap: Gap, epochs: Epochs) -> CaptureBlock {
    CaptureBlock {
        block_seq: seq,
        stream: StreamId(0),
        sample_begin: begin,
        frame_count: n as u32,
        source_channels: 2,
        channel: 0,
        format: crate::boundary::SampleFormat::I16,
        adc_begin_ns: None,
        adc_end_ns: None,
        capture_uncertainty_ns: None,
        stamp_quality: StampQuality::Qualified,
        callback_entry_ns: crate::boundary::MonoNs(0),
        delivery_publish_ns: crate::boundary::MonoNs(0),
        epochs,
        gap_before: gap,
        status: 0,
    }
}

fn common() -> Common {
    Common {
        duration_s: 0.12,
        acquire_hop_s: 0.00125,
        acquire_span_s: 0.139,
        frequencies: [Rational::integer(1400), Rational::integer(1600)],
    }
}

fn request(id: RequestId, support: SampleRange, valid: SampleRange, params: RxParams) -> RxRequest {
    RxRequest {
        id,
        support,
        valid,
        release_sample: support.end(),
        cutoff_sample: support.end(),
        common: common(),
        params,
    }
}

fn config(history_samples: u32, tones: Tones, start: i64) -> Config {
    Config {
        history_samples,
        hann_cache_blocks: Config::HANN_CACHE_BLOCKS,
        slots: 4,
        arithmetic: Arithmetic::Scalar,
        tones,
        start,
        connect_gen: 0,
        rebuild: false,
        trials: false,
        unit_policy: None,
    }
}

fn recording(history_samples: u32, tones: Tones) -> Config {
    Config {
        trials: true,
        ..config(history_samples, tones, 0)
    }
}

fn rx(history_samples: u32, start: i64) -> P1Rx {
    P1Rx::new(config(history_samples, Tones::Request, start), Zero).unwrap()
}

/// Feeds `pcm` from the receiver's frontier in blocks of `n`.
fn feed(rx: &mut P1Rx, seq: &mut u64, begin: i64, pcm: &[f32], n: usize) {
    let mut at = 0;
    while at < pcm.len() {
        let count = n.min(pcm.len() - at);
        rx.ingest(
            &block(*seq, begin + at as i64, count, Gap::None, Epochs::default()),
            &pcm[at..at + count],
        )
        .unwrap();
        *seq += 1;
        at += count;
    }
}

fn verdict(rx: &mut P1Rx) -> RxVerdict {
    match rx.step().unwrap() {
        StepOutcome::Verdict(v) => v,
        other => panic!("expected a verdict, got {other:?}"),
    }
}

fn timing(at_s: f64) -> RxParams {
    RxParams::Timing { at_s }
}

fn arithmetics() -> Vec<Arithmetic> {
    [Arithmetic::Scalar, Arithmetic::Neon]
        .into_iter()
        .filter(|a| Arithmetic::from_id(a.id()).is_ok())
        .collect()
}

fn bits(series: &crate::receive::p1_tones::Series) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    (
        series
            .sums
            .iter()
            .flatten()
            .flatten()
            .map(|v| v.to_bits())
            .collect(),
        series
            .magnitudes
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect(),
        series
            .powers
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect(),
    )
}

/// The stream identity's definition: a fresh bank from `4096·⌊support/4096⌋`
/// holding the samples inside `valid` and zeros outside.
fn fresh(
    tape: &[f32],
    origin: i64,
    support: SampleRange,
    valid: SampleRange,
    sps: usize,
    readout: Readout,
    arithmetic: Arithmetic,
) -> crate::receive::p1_tones::Series {
    let start = support.begin().div_euclid(4096) * 4096;
    let samples: Vec<f32> = (start..support.end())
        .map(|s| {
            if valid.contains(s) {
                tape[(s - origin) as usize]
            } else {
                0.0
            }
        })
        .collect();
    let mut bank =
        ToneBank::with_arithmetic(start, samples.len(), p1_connect::fixed_pair(), arithmetic)
            .unwrap();
    bank.push(start, &samples).unwrap();
    bank.read_variant(support.begin(), support.len() as usize, sps, false, readout)
        .unwrap()
}

/// The stream bank and history as a receiver holds them, with a read's scratch.
struct Banks {
    history: RefCell<History>,
    tones: RefCell<StreamTones>,
    scratch: ToneScratch,
}

impl Banks {
    fn new(h: usize, origin: i64, arithmetic: Arithmetic) -> Self {
        Self {
            history: RefCell::new(History::new(h, origin)),
            tones: RefCell::new(
                work::complete(StreamTones::new_work(h, origin, arithmetic)).unwrap(),
            ),
            scratch: work::complete(ToneScratch::new_work(arithmetic)),
        }
    }

    fn ingest(&self, b: &CaptureBlock, pcm: &[f32]) {
        self.history.borrow_mut().ingest(b, pcm, i64::MAX).unwrap();
        work::complete(self.tones.borrow_mut().push_work(b.sample_begin, pcm));
    }

    fn read(
        &mut self,
        support: SampleRange,
        valid: SampleRange,
        sps: usize,
        readout: Readout,
    ) -> crate::receive::p1_tones::Series {
        let read = self.scratch.read_work(
            &self.tones,
            &self.history,
            span(support),
            span(valid),
            sps,
            readout,
        );
        work::complete(read).unwrap().0
    }
}

#[test]
fn shared_tone_reads_equal_the_stream_identity_for_every_partition() {
    // A ring of four segments wraps several times over the tape.
    let h = 4 * 4096;
    let origin = -5003;
    let tape = audio(70_000, 7101);
    for arithmetic in arithmetics() {
        for partition in [1, 127, 128, 4096, 4097, 333] {
            let mut banks = Banks::new(h, origin, arithmetic);
            let mut checked = 0;
            let mut seq = 0;
            let mut at = 0;
            while at < tape.len() {
                let n = partition.min(tape.len() - at);
                let begin = origin + at as i64;
                let b = block(seq, begin, n, Gap::None, Epochs::default());
                banks.ingest(&b, &tape[at..at + n]);
                seq += 1;
                at += n;
                let (end, low) = {
                    let history = banks.history.borrow();
                    (history.end(), history.floor())
                };
                if end - origin < 13_000 || (at / n) % (9_000 / n).max(1) != 0 {
                    continue;
                }
                for (support, valid) in [
                    // Aligned and unaligned edges, padding on both sides, one segment.
                    (range(end - 9_000, end), range(end - 9_000, end)),
                    (range(end - 9_000, end - 10), range(end - 8_000, end - 700)),
                    (range(low, end), range(low + 4096, end - 4096)),
                    (range(low, end), range(low, end)),
                    (
                        range(end - 3_000, end - 2_000),
                        range(end - 2_900, end - 2_100),
                    ),
                    (range(end - 6_000, end), range(end - 1_000, end - 1_000)),
                ] {
                    for sps in [240, 480] {
                        for readout in [Readout::All, Readout::Magnitudes, Readout::Powers] {
                            let expected =
                                fresh(&tape, origin, support, valid, sps, readout, arithmetic);
                            let actual = banks.read(support, valid, sps, readout);
                            assert_eq!(bits(&actual), bits(&expected), "{support:?} {valid:?}");
                            checked += 1;
                        }
                    }
                }
            }
            assert!(checked > 0);
        }
    }
}

#[test]
fn a_gap_never_leaks_into_shared_segments_after_it() {
    let h = 16 * 4096;
    let tape = audio(40_000, 18001);
    for arithmetic in arithmetics() {
        let mut banks = Banks::new(h, 0, arithmetic);
        // 10_001..10_777 is never delivered.
        for (seq, (begin, end, gap)) in [(0, 10_001, Gap::None), (10_777, 40_000, Gap::Known(776))]
            .into_iter()
            .enumerate()
        {
            let b = block(
                seq as u64,
                begin,
                end as usize - begin as usize,
                gap,
                Epochs::default(),
            );
            banks.ingest(&b, &tape[begin as usize..end as usize]);
        }
        for (support, valid) in [
            (range(10_777, 30_000), range(10_777, 30_000)),
            (range(10_000, 30_000), range(12_288, 29_000)),
            (range(0, 10_001), range(0, 10_001)),
        ] {
            for sps in [240, 480] {
                let expected = fresh(&tape, 0, support, valid, sps, Readout::All, arithmetic);
                let actual = banks.read(support, valid, sps, Readout::All);
                assert_eq!(bits(&actual), bits(&expected), "{support:?}");
            }
        }
    }
}

fn local_profile(audio: &[f32]) -> crate::receive::p1_hann::Profile {
    let mut bank = HannBank::new(0, audio.len(), 0).unwrap();
    bank.push(0, audio).unwrap();
    bank.profile(0, audio.len(), false).unwrap()
}

fn masked(tape: &[f32], support: SampleRange, valid: SampleRange) -> Vec<f32> {
    (support.begin()..support.end())
        .map(|s| {
            if valid.contains(s) {
                tape[s as usize]
            } else {
                0.0
            }
        })
        .collect()
}

#[test]
fn hann_arena_profiles_equal_n4026_and_share_blocks() {
    let tape = audio(60_000, 18002);
    let mut history = History::new(64 * 1024, 0);
    history
        .ingest(
            &block(0, 0, tape.len(), Gap::None, Epochs::default()),
            &tape,
            i64::MAX,
        )
        .unwrap();
    let history = RefCell::new(history);
    let arena = work::complete(HannArena::new_work(4096, 64 * 1024)).unwrap();
    let read = |support: SampleRange, valid: SampleRange, generation| {
        let mut w = HannWork::default();
        let p = work::complete(arena.profile_work(
            &history,
            generation,
            support.begin(),
            support.len() as usize,
            span(valid),
            0,
            &mut w,
        ))
        .unwrap();
        (p, w)
    };
    let cases = [
        (range(1_000, 31_000), range(1_000, 31_000)),
        // Same residue mod 48: every interior block is shared.
        (
            range(1_000 + 48 * 50, 31_000 + 48 * 50),
            range(1_000 + 48 * 50, 31_000 + 48 * 50),
        ),
        // Another residue, and padded edges, coexist.
        (range(1_017, 20_000), range(1_200, 19_000)),
        (range(1_000, 31_000), range(1_100, 30_950)),
    ];
    let mut results = Vec::new();
    for (support, valid) in cases {
        let (p, w) = read(support, valid, 0);
        let expected = local_profile(&masked(&tape, support, valid));
        assert_eq!(p.p1, expected.p1);
        assert_eq!(p.wide, expected.wide);
        assert_eq!(p.centres, expected.centres);
        results.push(w);
    }
    // A profile holds each block once while its frames slide over it.
    let frames = local_profile(&tape[1_000..31_000]).p1.len() as u64;
    assert_eq!((results[0].computed, results[0].shared), (frames + 19, 0));
    assert_eq!(
        (results[1].computed, results[1].shared),
        (50, frames + 19 - 50)
    );
    // The padded read shares nothing at its edges with the full one.
    assert!(results[3].computed >= 2);
    // A new connect generation never shares the old one's blocks.
    let (_, w) = read(cases[0].0, cases[0].1, 1);
    assert_eq!(w.computed, results[0].computed);
}

#[test]
fn hann_eviction_skips_held_blocks_and_counts_rebuilds() {
    let tape = audio(40_000, 18003);
    let mut history = History::new(64 * 1024, 0);
    history
        .ingest(
            &block(0, 0, tape.len(), Gap::None, Epochs::default()),
            &tape,
            i64::MAX,
        )
        .unwrap();
    // One frame's worth: every hold past it must evict a released block.
    let history = RefCell::new(history);
    let arena = work::complete(HannArena::new_work(p1_hann::BLOCKS, 64 * 1024)).unwrap();
    let support = range(0, 30_000);
    let mut first = HannWork::default();
    let p =
        work::complete(arena.profile_work(&history, 0, 0, 30_000, span(support), 0, &mut first))
            .unwrap();
    assert_eq!(p.p1, local_profile(&tape[..30_000]).p1);
    assert!(first.evictions > 0 && first.rebuilt == 0);
    let mut again = HannWork::default();
    let q =
        work::complete(arena.profile_work(&history, 0, 0, 30_000, span(support), 0, &mut again))
            .unwrap();
    assert_eq!(q.p1, p.p1);
    assert!(again.rebuilt > 0);
    assert_eq!(arena.bytes(), p1_hann::BLOCKS * 2160);
}

#[test]
fn verdicts_dispositions_and_requests_are_sequenced() {
    let mut rx = rx(96_000, 0);
    assert_eq!(rx.step().unwrap(), StepOutcome::Idle);
    let r = |o| {
        request(
            RequestId::new(0, o),
            range(0, 12_000),
            range(0, 12_000),
            timing(0.05),
        )
    };
    assert_eq!(
        rx.submit(&r(1)),
        Err(RxFault::SeqFault(SeqFault {
            expected: 0,
            got: 1
        }))
    );
    rx.submit(&r(0)).unwrap();
    assert!(matches!(rx.submit(&r(0)), Err(RxFault::SeqFault(_))));
    rx.submit(&r(1)).unwrap();
    assert_eq!(
        rx.step().unwrap(),
        StepOutcome::WaitingForSupport { until: 12_000 }
    );
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &audio(12_000, 1), 128);
    let a = verdict(&mut rx);
    let b = verdict(&mut rx);
    assert_eq!((a.seq, a.id.ordinal(), b.seq, b.id.ordinal()), (0, 0, 1, 1));
    assert_eq!(a.status, RxStatus::Complete);
    assert!(a.counters.units > 0);
    assert_eq!(rx.step().unwrap(), StepOutcome::Idle);
    let d = rx.cancel(b.id).unwrap();
    let c = rx.commit(a.id).unwrap();
    assert_eq!(
        (d.seq, d.kind, c.seq, c.kind),
        (0, DispositionKind::Cancelled, 1, DispositionKind::Committed)
    );
    // A block repeated, skipped or out of place stops the run.
    let next = audio(10, 2);
    assert!(matches!(
        rx.ingest(
            &block(seq + 1, 12_000, 10, Gap::None, Epochs::default()),
            &next
        ),
        Err(RxFault::SeqFault(_))
    ));
    assert_eq!(
        rx.ingest(&block(seq, 12_001, 10, Gap::None, Epochs::default()), &next),
        Err(RxFault::Discontinuous {
            expected: 12_000,
            got: 12_001
        })
    );
}

#[test]
fn commit_and_cancel_follow_the_lifecycle_table() {
    let mut rx = rx(96_000, 0);
    let ids: Vec<_> = (0..3).map(|o| RequestId::new(0, o)).collect();
    for (o, &id) in ids.iter().enumerate() {
        let end = 12_000 + 1_000 * o as i64;
        rx.submit(&request(id, range(0, end), range(0, end), timing(0.05)))
            .unwrap();
    }
    // Queued: not disposable, and a cancel means it never runs.
    assert_eq!(
        rx.commit(ids[2]),
        Err(RxFault::NotDisposable { id: ids[2] })
    );
    assert_eq!(rx.cancel(ids[2]).unwrap().kind, DispositionKind::Cancelled);
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &audio(20_000, 3), 4096);
    let a = verdict(&mut rx);
    let b = verdict(&mut rx);
    assert_eq!(rx.step().unwrap(), StepOutcome::Idle);
    assert_eq!((a.id, b.id), (ids[0], ids[1]));
    // Complete and undisposed: commit applies, cancel discards.
    assert_eq!(rx.commit(a.id).unwrap().kind, DispositionKind::Committed);
    assert_eq!(rx.cancel(b.id).unwrap().kind, DispositionKind::Cancelled);
    // Disposed: neither.
    for id in [a.id, b.id, ids[2]] {
        assert_eq!(rx.commit(id), Err(RxFault::NotDisposable { id }));
        assert_eq!(rx.cancel(id), Err(RxFault::NotDisposable { id }));
    }
    // Dispositions never release outputs.
    assert!(rx.outputs(a.outputs).is_some() && rx.outputs(b.outputs).is_some());
}

fn packet_request(o: u32, support: SampleRange) -> RxRequest {
    request(RequestId::new(0, o), support, support, RxParams::Packet)
}

/// The memory N4026's expected read proposes from `memory` over `samples`.
fn proposed(memory: &PacketMemory, samples: &[f32]) -> PacketMemory {
    p1_decision::expected(memory, samples, Arithmetic::Scalar)
        .unwrap()
        .state
}

#[test]
fn releasing_outputs_never_discards_an_undisposed_proposal() {
    let mut rx = rx(96_000, 0);
    let tape = audio(60_000, 4);
    rx.submit(&packet_request(0, range(0, 60_000))).unwrap();
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &tape, 128);
    let v = verdict(&mut rx);
    let Some(RxOutputs::Packet {
        ops,
        memory_version,
        ..
    }) = rx.outputs(v.outputs)
    else {
        panic!("packet outputs")
    };
    assert_eq!(*memory_version, 1);
    assert!(matches!(ops[0], MemoryOp::Append { baud: 100, .. }));
    rx.release(v.outputs);
    assert_eq!(rx.outputs(v.outputs), None);
    assert_eq!(rx.state().memory_version, 0);
    assert_eq!(rx.commit(v.id).unwrap().kind, DispositionKind::Committed);
    let expected = proposed(&PacketMemory::default(), &tape);
    assert!(!expected.lanes[0].copies.is_empty());
    assert_eq!(rx.state().memory, expected);
    assert_eq!(rx.state().memory_version, 1);
}

#[test]
fn a_cleared_memory_refuses_an_older_proposal() {
    let mut rx = P1Rx::new(
        Config {
            slots: 8,
            ..config(96_000, Tones::Request, 0)
        },
        Zero,
    )
    .unwrap();
    let tape = audio(60_000, 5);
    for o in 0..2 {
        rx.submit(&packet_request(o, range(0, 60_000))).unwrap();
    }
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &tape, 4096);
    let old = [verdict(&mut rx).id, verdict(&mut rx).id];
    rx.clear_memory().unwrap();
    assert_eq!(rx.state().memory_version, 1);
    for id in old {
        assert_eq!(rx.commit(id), Err(RxFault::Stale));
        // A refused commit leaves the proposal undisposed, never dropped.
        assert_eq!(rx.cancel(id).unwrap().kind, DispositionKind::Cancelled);
    }
    // Proposals against the cleared memory: the first commit moves memory,
    // so its sibling is stale in turn.
    for o in 2..4 {
        rx.submit(&packet_request(o, range(0, 60_000))).unwrap();
    }
    let new = [verdict(&mut rx).id, verdict(&mut rx).id];
    rx.commit(new[0]).unwrap();
    assert_eq!(rx.commit(new[1]), Err(RxFault::Stale));
    let cleared = PacketMemory::default();
    assert_eq!(rx.state().memory, proposed(&cleared, &tape));
    assert_eq!(rx.state().memory_version, 2);
    // Snapshots restore semantic state only.
    let saved = rx.state().clone();
    rx.clear_memory().unwrap();
    rx.restore(saved.clone());
    assert_eq!(rx.state(), &saved);
}

#[test]
fn release_advances_the_slot_generation() {
    let mut rx = P1Rx::new(
        Config {
            slots: 1,
            ..config(96_000, Tones::Request, 0)
        },
        Zero,
    )
    .unwrap();
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &audio(30_000, 6), 4096);
    let r = |o| {
        request(
            RequestId::new(0, o),
            range(0, 12_000),
            range(0, 12_000),
            timing(0.05),
        )
    };
    rx.submit(&r(0)).unwrap();
    assert_eq!(rx.submit(&r(1)), Err(RxFault::Capacity));
    let a = verdict(&mut rx);
    rx.commit(a.id).unwrap();
    // The record is gone but the outputs still hold the one slot.
    assert_eq!(rx.submit(&r(1)), Err(RxFault::Capacity));
    rx.release(a.outputs);
    rx.release(a.outputs);
    rx.submit(&r(1)).unwrap();
    let b = verdict(&mut rx);
    assert_eq!(b.outputs.slot, a.outputs.slot);
    assert_eq!(b.outputs.generation, a.outputs.generation + 1);
    // A stale reference neither reads nor frees the slot's new occupant.
    rx.release(a.outputs);
    assert_eq!(rx.outputs(a.outputs), None);
    assert!(rx.outputs(b.outputs).is_some());
}

#[test]
fn reset_cancels_in_request_order_and_clears_without_new_ordinals() {
    let mut rx = rx(96_000, 0);
    let ids: Vec<_> = (0..3).map(|o| RequestId::new(0, o)).collect();
    rx.submit(&packet_request(0, range(0, 12_000))).unwrap();
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &audio(12_000, 7), 128);
    let done = verdict(&mut rx);
    rx.submit(&request(
        ids[1],
        range(0, 20_000),
        range(0, 20_000),
        timing(0.05),
    ))
    .unwrap();
    rx.submit(&request(
        ids[2],
        range(0, 21_000),
        range(0, 21_000),
        timing(0.05),
    ))
    .unwrap();
    assert!(matches!(rx.reset(2, 12_000), Err(RxFault::SeqFault(_))));
    rx.reset(1, 12_000).unwrap();
    let mut out = [Disposition {
        seq: 0,
        id: ids[0],
        kind: DispositionKind::Committed,
    }; 2];
    assert_eq!(rx.drain_dispositions(&mut out), 2);
    let mut rest = out;
    assert_eq!(rx.drain_dispositions(&mut rest), 1);
    assert_eq!(rx.drain_dispositions(&mut rest), 0);
    let all = [out[0], out[1], rest[0]];
    assert_eq!(all.map(|d| d.id), [ids[0], ids[1], ids[2]]);
    assert_eq!(all.map(|d| d.seq), [0, 1, 2]);
    assert!(all.iter().all(|d| d.kind == DispositionKind::Cancelled));
    // Queued ones never get a verdict, and the old proposal was discarded.
    assert_eq!(rx.step().unwrap(), StepOutcome::Idle);
    assert_eq!(rx.state().memory, PacketMemory::default());
    assert_eq!(rx.state().memory_version, 1);
    assert!(rx.outputs(done.outputs).is_some());
    // The new connect starts its ordinals again; the old one is stale.
    let old = request(
        RequestId::new(0, 3),
        range(12_000, 24_000),
        range(12_000, 24_000),
        timing(0.05),
    );
    assert_eq!(rx.submit(&old), Err(RxFault::Stale));
    let early = RequestId::new(1, 0);
    assert_eq!(
        rx.submit(&request(
            early,
            range(11_000, 23_000),
            range(11_000, 23_000),
            timing(0.05)
        )),
        Err(RxFault::CoverageLost {
            id: early,
            range: range(11_000, 12_000)
        })
    );
    let id = RequestId::new(1, 0);
    rx.submit(&request(
        id,
        range(11_000, 23_000),
        range(12_000, 23_000),
        timing(0.05),
    ))
    .unwrap();
    feed(&mut rx, &mut seq, 12_000, &audio(11_000, 8), 128);
    assert_eq!(verdict(&mut rx).status, RxStatus::Complete);
}

#[test]
fn missing_capture_is_incomplete_never_zero_filled() {
    let mut rx = rx(96_000, 0);
    let tape = audio(30_000, 9);
    let ids: Vec<_> = (0..4).map(|o| RequestId::new(0, o)).collect();
    rx.submit(&request(
        ids[0],
        range(0, 12_000),
        range(0, 12_000),
        timing(0.05),
    ))
    .unwrap();
    rx.submit(&request(
        ids[1],
        range(1_000, 13_000),
        range(1_000, 13_000),
        timing(0.05),
    ))
    .unwrap();
    rx.submit(&request(
        ids[2],
        range(14_000, 26_000),
        range(14_000, 26_000),
        timing(0.05),
    ))
    .unwrap();
    rx.submit(&request(
        ids[3],
        range(18_000, 31_000),
        range(18_000, 30_000),
        timing(0.05),
    ))
    .unwrap();
    rx.ingest(
        &block(0, 0, 12_500, Gap::None, Epochs::default()),
        &tape[..12_500],
    )
    .unwrap();
    rx.ingest(
        &block(1, 13_000, 17_000, Gap::Known(500), Epochs::default()),
        &tape[13_000..],
    )
    .unwrap();
    assert_eq!(verdict(&mut rx).status, RxStatus::Complete);
    let v = verdict(&mut rx);
    assert_eq!(
        v.status,
        RxStatus::Incomplete {
            missing: range(12_500, 13_000)
        }
    );
    assert_eq!(rx.outputs(v.outputs), None);
    assert_eq!(v.decision_digest, Digest([0; 32]));
    assert_eq!(verdict(&mut rx).status, RxStatus::Complete);
    // EOF before a waiting request's support: incomplete, a script defect.
    assert_eq!(
        rx.step().unwrap(),
        StepOutcome::WaitingForSupport { until: 31_000 }
    );
    assert_eq!(
        rx.finish(29_000),
        Err(RxFault::Discontinuous {
            expected: 30_000,
            got: 29_000
        })
    );
    rx.finish(30_000).unwrap();
    assert_eq!(
        verdict(&mut rx).status,
        RxStatus::Incomplete {
            missing: range(30_000, 31_000)
        }
    );
    assert_eq!(
        rx.ingest(&block(2, 30_000, 1, Gap::None, Epochs::default()), &[0.0]),
        Err(RxFault::Stale)
    );
}

#[test]
fn an_epoch_change_inside_the_support_makes_it_stale() {
    let mut rx = rx(96_000, 0);
    let tape = audio(30_000, 10);
    let ids = [RequestId::new(0, 0), RequestId::new(0, 1)];
    rx.submit(&request(
        ids[0],
        range(0, 20_000),
        range(0, 20_000),
        timing(0.05),
    ))
    .unwrap();
    rx.submit(&request(
        ids[1],
        range(10_000, 22_000),
        range(10_000, 22_000),
        timing(0.05),
    ))
    .unwrap();
    let drift = Epochs {
        loss: 0,
        mapping: 1,
    };
    rx.ingest(
        &block(0, 0, 10_000, Gap::None, Epochs::default()),
        &tape[..10_000],
    )
    .unwrap();
    let receipt = rx
        .ingest(&block(1, 10_000, 20_000, Gap::None, drift), &tape[10_000..])
        .unwrap();
    assert_eq!(receipt.epochs, drift);
    let v = verdict(&mut rx);
    assert_eq!((v.status, v.support_epochs), (RxStatus::Stale, drift));
    let w = verdict(&mut rx);
    assert_eq!((w.status, w.support_epochs), (RxStatus::Complete, drift));
    // Older epochs, and an unknown gap, are refused or recorded.
    assert_eq!(
        rx.ingest(&block(2, 30_000, 1, Gap::None, Epochs::default()), &[0.0]),
        Err(RxFault::Stale)
    );
}

#[test]
fn ingest_refuses_before_overwriting_a_needed_sample() {
    let h = 4 * 4096;
    let mut rx = rx(h as u32 - 100, 0);
    let tape = audio(40_000, 11);
    let id = RequestId::new(0, 0);
    // History rounds up to whole segments.
    let r = rx
        .ingest(
            &block(0, 0, 4_000, Gap::None, Epochs::default()),
            &tape[..4_000],
        )
        .unwrap();
    assert_eq!(r.history_samples, h as u32);
    rx.submit(&request(
        id,
        range(2_000, 30_000),
        range(3_000, 30_000),
        timing(0.05),
    ))
    .unwrap();
    let r = rx
        .ingest(
            &block(1, 4_000, 15_000, Gap::None, Epochs::default()),
            &tape[4_000..19_000],
        )
        .unwrap();
    assert_eq!(r.retired_floor, 2_616.min(3_000));
    assert_eq!(rx.counters().history_high_water_samples, 16_000);
    assert!(rx.counters().history_high_water_samples <= h as u64);
    // Up to end - h == 3_000 the needed sample survives; one more would
    // overwrite it, and the block is refused whole.
    rx.ingest(
        &block(2, 19_000, 384, Gap::None, Epochs::default()),
        &tape[19_000..19_384],
    )
    .unwrap();
    assert_eq!(rx.counters().history_high_water_samples, h as u64);
    assert_eq!(
        rx.ingest(
            &block(3, 19_384, 1, Gap::None, Epochs::default()),
            &tape[19_384..19_385]
        ),
        Err(RxFault::Capacity)
    );
    rx.cancel(id).unwrap();
    rx.ingest(
        &block(3, 19_384, 616, Gap::None, Epochs::default()),
        &tape[19_384..20_000],
    )
    .unwrap();
    let late = RequestId::new(0, 1);
    assert_eq!(
        rx.submit(&request(
            late,
            range(3_000, 9_000),
            range(3_000, 9_000),
            timing(0.05)
        )),
        Err(RxFault::CoverageLost {
            id: late,
            range: range(3_000, 20_000 - h as i64)
        })
    );
}

#[test]
fn storage_stays_within_the_stated_bounds() {
    let h = 1_126_400;
    let rx = P1Rx::new(config(h, Tones::Stream, 0), Zero).unwrap();
    let h = h as usize;
    let s = rx.storage();
    assert_eq!(
        (s.history, s.tones, s.side, s.hann),
        (
            4 * h,
            16 * h + 32 * (h / 8 + 1),
            16 * 8192 + 32 * (8192 / 8 + 1),
            4096 * 2160,
        )
    );
    // Hash tables round their capacity up; the index stays within twice the
    // entries it was sized for: the arena's blocks with their Rc pointers
    // and counts, and the evicted set's one key per block start in the history.
    let entry = size_of::<p1_hann::Key>();
    let sized = 4096 * (2 * entry + 2 * 4 + 3 * size_of::<usize>()) + h / 48 * entry;
    assert!(
        (sized..=2 * sized).contains(&s.hann_index),
        "{}",
        s.hann_index
    );
    assert_eq!(rx.storage().tones, 22_528_032);
    // A read's own core: its state and the 1400 and 1600 Hz tables, whose
    // periods are 240 and 30 samples.
    let core = size_of::<crate::receive::p1_tones::ToneCore>();
    assert_eq!(s.read_core, core + 8 * (240 + 30));
    let plain = P1Rx::new(config(h as u32, Tones::Request, 0), Zero).unwrap();
    let p = plain.storage();
    assert_eq!((p.tones, p.side, p.read_core), (0, 0, 0));
    assert_eq!(s.trials, 0);
    let rows = P1Rx::new(recording(h as u32, Tones::Request), Zero).unwrap();
    assert_eq!(
        rows.storage().trials,
        TRIAL_ROWS_MAX * std::mem::size_of::<TrialRow>()
    );
}

/// Runs one request through a fresh receiver fed in blocks of `partition`.
fn serve_one(
    tones: Tones,
    tape: &[f32],
    support: SampleRange,
    valid: SampleRange,
    params: RxParams,
    partition: usize,
) -> (RxVerdict, RxOutputs) {
    let mut rx = P1Rx::new(config(1 << 20, tones, 0), Zero).unwrap();
    rx.submit(&request(RequestId::new(0, 0), support, valid, params))
        .unwrap();
    let mut seq = 0;
    feed(
        &mut rx,
        &mut seq,
        0,
        &tape[..support.end() as usize],
        partition,
    );
    let v = verdict(&mut rx);
    assert_eq!(v.status, RxStatus::Complete);
    assert!(v.counters.units > 0);
    let outputs = rx.outputs(v.outputs).unwrap().clone();
    (v, outputs)
}

fn grid_params() -> RxParams {
    RxParams::Grid {
        since_tx: 0,
        positions_s: [0.098, 0.1, 0.104, 0.2].into_iter().collect(),
        threshold: -1.0e9,
    }
}

#[test]
fn served_kinds_equal_their_kernels_on_request_audio() {
    let tape = with_cs(audio(80_000, 12), 30_000);
    let support = range(25_200, 61_200);
    let valid = range(25_300, 61_000);
    let local = masked(&tape, support, valid);
    let arithmetic = Arithmetic::Scalar;
    let grid_config = p1_grid::Config {
        baud: 100,
        duration: 0.12,
        frequencies: p1_connect::fixed_pair(),
        threshold: -1.0e9,
        msb_first: false,
        stop_first: true,
    };

    let (v, out) = serve_one(Tones::Request, &tape, support, valid, grid_params(), 128);
    let g = p1_grid::read(&local, &[0.098, 0.1, 0.104, 0.2], &grid_config, arithmetic).unwrap();
    let selected = g.selected.map(|i| {
        let t = &g.trials[i];
        let (index, errors, sense) = t.cs.unwrap();
        (
            crate::boundary::Control {
                index: index as u8,
                errors: errors as u8,
                sense,
            },
            t.position,
            t.excess.unwrap(),
        )
    });
    assert!(selected.is_some());
    assert_eq!(
        out,
        RxOutputs::Grid {
            selected,
            trials: g.trials.len() as u32
        }
    );
    assert!(v.counters.hann_blocks_computed > 0);
    assert_eq!(v.counters.samples_reread, valid.len());

    let (_, out) = serve_one(
        Tones::Request,
        &tape,
        support,
        valid,
        RxParams::Profile,
        4097,
    );
    let p = local_profile(&local);
    assert_eq!(
        out,
        RxOutputs::Profile {
            p1: p.p1.into_vec(),
            wide: p.wide.into_vec(),
            centres: p.centres.into_vec()
        }
    );

    let (_, out) = serve_one(Tones::Request, &tape, support, valid, timing(0.1), 128);
    let (r, consumed) = p1_acquire::timing_support(local.len(), 0.1).unwrap();
    let x: Vec<f64> = local[r.0 as usize..r.1 as usize]
        .iter()
        .map(|&v| v as f64)
        .collect();
    let t = p1_acquire::time_dev(&mut FftCache, consumed.then_some(x.as_slice()), r, 0.1).unwrap();
    assert_eq!(out, RxOutputs::Timing(t.result));

    let acquire = RxParams::Acquire {
        at_s: 0.1,
        duration_s: 0.12,
        span_s: 0.139,
    };
    let (_, out) = serve_one(Tones::Request, &tape, support, valid, acquire, 127);
    let (r, consumed) = p1_acquire::acquire_support(local.len(), 0.1, 0.12, 0.139).unwrap();
    let x: Vec<f64> = local[r.0 as usize..r.1 as usize]
        .iter()
        .map(|&v| v as f64)
        .collect();
    let a = p1_acquire::acquire(
        &mut FftCache,
        consumed.then_some(x.as_slice()),
        r,
        0.139,
        0.00125,
    )
    .unwrap();
    assert_eq!(
        out,
        RxOutputs::Acquire {
            acquired: a.result.map(|(c, off, s)| crate::boundary::Acquired {
                control: c as u32,
                offset_s: off as f64 / 48000.0,
                sense: s,
            }),
            trials: a.trials.len() as u32,
        }
    );

    let (_, out) = serve_one(
        Tones::Request,
        &tape,
        support,
        valid,
        RxParams::Control { at_s: 0.1 },
        128,
    );
    let c = p1_control::read(&local, 0.1, "session", arithmetic).unwrap();
    let (index, errors, sense) = c.cs.unwrap();
    assert_eq!(
        out,
        RxOutputs::Control {
            control: Some(crate::boundary::Control {
                index: index as u8,
                errors: errors as u8,
                sense,
            }),
            source: Some(if c.source == Some("head") {
                crate::boundary::ControlSource::Head
            } else {
                crate::boundary::ControlSource::Anchor
            }),
        }
    );
    // Past the support's end, as N4026's live read answers it.
    let (_, out) = serve_one(
        Tones::Request,
        &tape,
        support,
        valid,
        RxParams::Control { at_s: 0.9 },
        128,
    );
    assert_eq!(
        out,
        RxOutputs::Control {
            control: None,
            source: None
        }
    );

    let (_, out) = serve_one(
        Tones::Request,
        &tape,
        support,
        valid,
        RxParams::Packet,
        4096,
    );
    let p = p1_decision::expected(&PacketMemory::default(), &local, arithmetic).unwrap();
    assert_eq!(out, super::serve::packet(&p, 0).unwrap());

    let rolling = RxParams::Rolling {
        acquiring: true,
        linked: false,
        mycall: ArrayVec::new(),
        strict: false,
        cs_max_errors: 0,
    };
    let (_, out) = serve_one(Tones::Request, &tape, support, valid, rolling, 4096);
    let mut scanner = p1_rolling::RxP1Rolling::new(
        &local,
        arithmetic.id(),
        0.5,
        true,
        true,
        false,
        None,
        false,
        1024,
    )
    .unwrap();
    scanner.live_config(0, 0.00125, 0.139);
    let _live = work::LiveScope::enter();
    scanner.complete(&[], &[]).unwrap();
    let expected =
        work::complete(super::serve::observations(scanner.record().observations)).unwrap();
    assert!(!expected.is_empty());
    assert_eq!(out, RxOutputs::Rolling(expected));
}

#[test]
fn stream_tones_serve_the_grid_identically_for_any_partition() {
    let tape = with_cs(audio(80_000, 13), 30_000);
    let support = range(25_200, 61_200);
    let valid = range(25_300, 61_000);
    let outputs: Vec<_> = [1, 127, 128, 4096, 4097]
        .into_iter()
        .map(|n| serve_one(Tones::Stream, &tape, support, valid, grid_params(), n))
        .collect();
    let RxOutputs::Grid { selected, .. } = &outputs[0].1 else {
        panic!("grid outputs")
    };
    assert!(selected.is_some());
    assert!(outputs.iter().all(|(_, o)| *o == outputs[0].1));
    assert!(outputs[0].0.counters.tone_blocks_built > 0);
    // Magnitudes are mathematically equal to N4026's; the decision agrees.
    let (_, request) = serve_one(Tones::Request, &tape, support, valid, grid_params(), 128);
    let RxOutputs::Grid {
        selected: other, ..
    } = request
    else {
        panic!("grid outputs")
    };
    assert_eq!(selected.map(|s| s.0), other.map(|s| s.0));
}

#[test]
fn identities_name_the_tone_origin() {
    let c = config(4096, Tones::Stream, 0);
    assert_eq!(c.identity(), "p1-f32-scalar-h64-stream-v1");
    assert_eq!(
        Config {
            tones: Tones::Request,
            ..c
        }
        .identity(),
        "p1-f32-scalar-h64-v2"
    );
}

/// The stream identity by definition: every read a fresh bank from
/// `4096·⌊begin/4096⌋` at absolute coordinates, holding the request's samples
/// inside `valid` and the read's held span, zeros elsewhere.
struct Fresh<'a> {
    tape: &'a [f32],
    support: SampleRange,
    valid: SampleRange,
    arithmetic: Arithmetic,
    reads: usize,
}

impl StreamPair for Fresh<'_> {
    async fn read(
        &mut self,
        start: i64,
        length: usize,
        held: (i64, i64),
        sps: usize,
        readout: Readout,
    ) -> Result<crate::receive::p1_tones::Series, &'static str> {
        let origin = self.support.begin();
        let lo = (origin + held.0).max(self.valid.begin());
        let hi = (origin + held.1).min(self.valid.end()).max(lo);
        self.reads += 1;
        Ok(fresh(
            self.tape,
            0,
            range(origin + start, origin + start + length as i64),
            range(lo, hi),
            sps,
            readout,
            self.arithmetic,
        ))
    }
}

fn rolling_params() -> RxParams {
    RxParams::Rolling {
        acquiring: true,
        linked: false,
        mycall: ArrayVec::new(),
        strict: false,
        cs_max_errors: 0,
    }
}

/// Each tone-reading kind run directly on request audio with `marks`.
fn direct(
    params: &RxParams,
    local: &[f32],
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> RxOutputs {
    let arithmetic = marks.arithmetic();
    match params {
        RxParams::Rolling { .. } => {
            let mut scanner = p1_rolling::RxP1Rolling::new(
                local,
                arithmetic.id(),
                0.5,
                true,
                true,
                false,
                None,
                false,
                1024,
            )
            .unwrap();
            scanner.live_config(0, 0.00125, 0.139);
            let _live = work::LiveScope::enter();
            work::complete(scanner.complete_work(&[], &[], marks)).unwrap();
            RxOutputs::Rolling(
                work::complete(super::serve::observations(scanner.record().observations)).unwrap(),
            )
        }
        RxParams::Control { at_s } => {
            let c = work::complete(p1_control::read_work(local, *at_s, "session", marks)).unwrap();
            RxOutputs::Control {
                control: c.cs.map(|(index, errors, sense)| crate::boundary::Control {
                    index: index as u8,
                    errors: errors as u8,
                    sense,
                }),
                source: c.source.map(|s| {
                    if s == "head" {
                        crate::boundary::ControlSource::Head
                    } else {
                        crate::boundary::ControlSource::Anchor
                    }
                }),
            }
        }
        RxParams::Packet => {
            let p = work::complete(p1_decision::expected_work(
                &PacketMemory::default(),
                local,
                marks,
            ))
            .unwrap();
            super::serve::packet(&p, 0).unwrap()
        }
        _ => unreachable!(),
    }
}

#[test]
fn every_tone_reading_kind_reads_the_stream_identity() {
    let tape = with_cs(audio(80_000, 14), 30_000);
    let support = range(25_200, 61_200);
    let valid = range(25_300, 61_000);
    let local = masked(&tape, support, valid);
    for arithmetic in arithmetics() {
        for params in [
            rolling_params(),
            RxParams::Control { at_s: 0.1 },
            RxParams::Packet,
        ] {
            let mut rx = P1Rx::new(
                Config {
                    arithmetic,
                    ..config(1 << 20, Tones::Stream, 0)
                },
                Zero,
            )
            .unwrap();
            rx.submit(&request(
                RequestId::new(0, 0),
                support,
                valid,
                params.clone(),
            ))
            .unwrap();
            let mut seq = 0;
            feed(&mut rx, &mut seq, 0, &tape[..61_200], 4096);
            let v = verdict(&mut rx);
            let shared = rx.outputs(v.outputs).unwrap().clone();
            let mut definition = Fresh {
                tape: &tape,
                support,
                valid,
                arithmetic,
                reads: 0,
            };
            let expected = direct(
                &params,
                &local,
                &mut MarkSpace::new(arithmetic, Some(&mut definition)),
            );
            assert!(definition.reads > 0, "{params:?}");
            assert!(v.counters.tone_blocks_built > 0, "{params:?}");
            assert_eq!(shared, expected, "{params:?}");
            if let RxOutputs::Rolling(o) = &shared {
                assert!(!o.is_empty());
            }
        }
    }
}

#[test]
fn stream_and_n4026_banks_agree_on_a_shared_rebase_and_phase() {
    // 61_440 is a multiple of 4096 and of both oscillator periods (240, 30),
    // so a bank at request zero and one at stream coordinates coincide.
    let origin = 61_440;
    let tape = with_cs(audio(origin as usize + 40_000, 15), origin as usize + 4_800);
    let support = range(origin, origin + 36_000);
    let local = &tape[origin as usize..origin as usize + 36_000];
    for params in [grid_params(), RxParams::Packet] {
        let run = |tones| {
            let mut rx = P1Rx::new(config(1 << 20, tones, 0), Zero).unwrap();
            rx.submit(&request(
                RequestId::new(0, 0),
                support,
                support,
                params.clone(),
            ))
            .unwrap();
            let mut seq = 0;
            feed(&mut rx, &mut seq, 0, &tape[..support.end() as usize], 4096);
            let v = verdict(&mut rx);
            rx.outputs(v.outputs).unwrap().clone()
        };
        assert_eq!(run(Tones::Stream), run(Tones::Request), "{params:?}");
    }
    let packet = |marks: &mut MarkSpace<'_, Fresh>| {
        work::complete(p1_packet::expected_work(local, marks)).unwrap()
    };
    let mut definition = Fresh {
        tape: &tape,
        support,
        valid: support,
        arithmetic: Arithmetic::Scalar,
        reads: 0,
    };
    assert!(
        packet(&mut MarkSpace::new(
            Arithmetic::Scalar,
            Some(&mut definition)
        )) == packet(&mut MarkSpace::new(Arithmetic::Scalar, None))
    );
}

#[test]
fn reads_across_the_ring_wrap_equal_their_definitions() {
    // A four-segment ring: the support 14_000..26_000 straddles its wrap.
    let tape = with_cs(audio(30_000, 16), 14_000 + 4_800);
    let support = range(14_000, 26_000);
    let valid = range(14_050, 25_900);
    let local = masked(&tape, support, valid);
    for arithmetic in arithmetics() {
        let mut rx = P1Rx::new(
            Config {
                arithmetic,
                ..config(4 * 4096, Tones::Stream, 0)
            },
            Zero,
        )
        .unwrap();
        for (o, params) in [RxParams::Packet, RxParams::Profile]
            .into_iter()
            .enumerate()
        {
            rx.submit(&request(
                RequestId::new(0, o as u32),
                support,
                valid,
                params,
            ))
            .unwrap();
        }
        let mut seq = 0;
        feed(&mut rx, &mut seq, 0, &tape[..26_000], 127);
        let packet = verdict(&mut rx);
        let profile = verdict(&mut rx);
        let mut definition = Fresh {
            tape: &tape,
            support,
            valid,
            arithmetic,
            reads: 0,
        };
        let expected = direct(
            &RxParams::Packet,
            &local,
            &mut MarkSpace::new(arithmetic, Some(&mut definition)),
        );
        assert_eq!(rx.outputs(packet.outputs), Some(&expected));
        let p = local_profile(&local);
        assert_eq!(
            rx.outputs(profile.outputs),
            Some(&RxOutputs::Profile {
                p1: p.p1.into_vec(),
                wide: p.wide.into_vec(),
                centres: p.centres.into_vec()
            })
        );
    }
}

/// One engine over a session of overlapping reads, the banks shared or
/// rebuilt per request; the outputs and their counters.
fn session(rebuild: bool, arithmetic: Arithmetic) -> Vec<(RxOutputs, WorkCounters)> {
    let tape = with_cs(audio(90_000, 18), 40_000);
    let reads = [
        (
            range(20_100, 56_100),
            range(20_100, 56_100),
            RxParams::Packet,
        ),
        (
            range(20_100, 56_100),
            range(20_150, 56_000),
            RxParams::Profile,
        ),
        (
            range(24_000, 60_000),
            range(24_000, 60_000),
            rolling_params(),
        ),
        (
            range(20_100, 56_100),
            range(20_150, 56_000),
            RxParams::Profile,
        ),
        (
            range(30_000, 62_000),
            range(30_100, 61_900),
            RxParams::Control { at_s: 0.2 },
        ),
    ];
    let mut rx = P1Rx::new(
        Config {
            arithmetic,
            rebuild,
            ..config(1 << 17, Tones::Stream, 0)
        },
        Zero,
    )
    .unwrap();
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &tape[..62_000], 128);
    reads
        .into_iter()
        .enumerate()
        .map(|(o, (support, valid, params))| {
            rx.submit(&request(
                RequestId::new(0, o as u32),
                support,
                valid,
                params,
            ))
            .unwrap();
            let v = verdict(&mut rx);
            let out = rx.outputs(v.outputs).unwrap().clone();
            rx.release(v.outputs);
            rx.commit(v.id).unwrap();
            (out, v.counters)
        })
        .collect()
}

#[test]
fn rebuilt_banks_read_the_shared_identity_and_redo_its_work() {
    for arithmetic in arithmetics() {
        let shared = session(false, arithmetic);
        let rebuilt = session(true, arithmetic);
        for (i, ((a, ca), (b, cb))) in shared.iter().zip(&rebuilt).enumerate() {
            assert_eq!(a, b, "read {i}");
            assert!(cb.tone_blocks_built > ca.tone_blocks_built, "read {i}");
        }
        let (_, again) = &shared[3];
        let (_, rebuilt_again) = &rebuilt[3];
        assert!(again.hann_blocks_shared > 0 && again.hann_blocks_computed == 0);
        assert!(rebuilt_again.hann_blocks_computed > 0 && rebuilt_again.hann_blocks_shared == 0);
    }
}

/// The rows a digest sees, by count and by whether any was selected.
struct Rows;

impl OutputDigests for Rows {
    async fn digests(&mut self, _: Option<&RxOutputs>, trials: TrialRows) -> Digests {
        let mut d = [0; 32];
        d[..4].copy_from_slice(&(trials.len() as u32).to_le_bytes());
        Digests {
            decision: Digest([0; 32]),
            bits: Digest([0; 32]),
            trials: Digest(d),
        }
    }
}

#[test]
fn packet_verdicts_carry_the_rows_their_read_records() {
    let tape = audio(70_000, 21);
    let (support, valid) = (range(4_000, 64_000), range(4_100, 63_900));
    let packet = request(RequestId::new(0, 0), support, valid, RxParams::Packet);
    let mut plain = P1Rx::new(config(1 << 17, Tones::Request, 0), Rows).unwrap();
    feed(&mut plain, &mut 0, 0, &tape, 4096);
    plain.submit(&packet).unwrap();
    let streamed = verdict(&mut plain);
    assert_eq!((streamed.trials.count, streamed.selected.len()), (0, 0));
    let mut rx = P1Rx::new(recording(1 << 17, Tones::Request), Rows).unwrap();
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &tape, 4096);
    rx.submit(&packet).unwrap();
    let v = verdict(&mut rx);
    assert_eq!(rx.outputs(v.outputs), plain.outputs(streamed.outputs));
    let mut rows = Vec::with_capacity(TRIAL_ROWS_MAX);
    let local = masked(&tape, support, valid);
    let direct = trials::recording(&mut rows, || {
        crate::receive::p1_decision::expected(&PacketMemory::default(), &local, Arithmetic::Scalar)
            .unwrap()
    });
    assert!(direct.ordinary.is_none() && !rows.is_empty());
    assert_eq!(v.trials.count as usize, rows.len());
    assert_eq!(v.trials.digest.0[..4], (rows.len() as u32).to_le_bytes());
    assert!(v.selected.is_empty());
    // A kind without packet candidates records none.
    rx.commit(v.id).unwrap();
    rx.submit(&request(RequestId::new(0, 1), support, valid, timing(0.1)))
        .unwrap();
    let t = verdict(&mut rx);
    assert_eq!(t.trials.count, 0);
}

#[test]
fn rows_past_their_cap_refuse_the_read_as_capacity() {
    let tape = audio(70_000, 21);
    let mut rx = P1Rx::new(recording(1 << 17, Tones::Request), Rows).unwrap();
    rx.trials = Vec::with_capacity(4);
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &tape, 4096);
    let (support, valid) = (range(4_000, 64_000), range(4_100, 63_900));
    rx.submit(&request(
        RequestId::new(0, 0),
        support,
        valid,
        RxParams::Packet,
    ))
    .unwrap();
    assert_eq!(rx.step(), Err(RxFault::Capacity));
    // The refused request's slot is free again.
    rx.submit(&request(RequestId::new(0, 1), support, valid, timing(0.1)))
        .unwrap();
}

#[test]
fn a_unit_observer_sees_every_unit_with_its_stage() {
    thread_local! {
        static SEEN: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    fn observe(stage: usize) {
        SEEN.with_borrow_mut(|s| s.push(stage));
    }
    let tape = with_cs(audio(40_000, 19), 10_000);
    let mut rx = P1Rx::new(config(1 << 16, Tones::Stream, 0), Zero).unwrap();
    let mut seq = 0;
    work::observe_units(Some(observe));
    feed(&mut rx, &mut seq, 0, &tape, 4096);
    rx.submit(&request(
        RequestId::new(0, 0),
        range(4_000, 40_000),
        range(4_000, 40_000),
        RxParams::Packet,
    ))
    .unwrap();
    let v = verdict(&mut rx);
    work::observe_units(None);
    let seen = SEEN.take();
    feed(&mut rx, &mut seq, 40_000, &[0.0; 128], 128);
    assert!(SEEN.with_borrow(Vec::is_empty));
    assert!(seen.iter().all(|&s| s < work::STAGES.len()));
    assert!(seen.len() as u64 > v.counters.units);
}

#[test]
fn refused_samples_and_kernels_leave_nothing_behind() {
    let mut rx = P1Rx::new(
        Config {
            slots: 1,
            ..config(96_000, Tones::Stream, 0)
        },
        Zero,
    )
    .unwrap();
    let mut pcm = audio(12_000, 17);
    pcm[5] = f32::NAN;
    let b = block(0, 0, pcm.len(), Gap::None, Epochs::default());
    assert!(matches!(rx.ingest(&b, &pcm), Err(RxFault::Kernel(_))));
    assert_eq!(rx.counters().samples_ingested, 0);
    pcm[5] = 0.0;
    rx.ingest(&b, &pcm).unwrap();
    let bad = RxParams::Grid {
        since_tx: 0,
        positions_s: [20.0].into_iter().collect(),
        threshold: 0.0,
    };
    rx.submit(&request(
        RequestId::new(0, 0),
        range(0, 12_000),
        range(0, 12_000),
        bad,
    ))
    .unwrap();
    assert!(matches!(rx.step(), Err(RxFault::Kernel(_))));
    // The failed request's slot is free again.
    rx.submit(&request(
        RequestId::new(0, 1),
        range(0, 12_000),
        range(0, 12_000),
        timing(0.05),
    ))
    .unwrap();
}

/// Continuous-phase FSK of `bits` (1 on 1400 Hz) from `at`, over `samples`.
fn fsk(samples: &mut [f32], at: usize, baud: usize, bits: impl IntoIterator<Item = bool>) {
    let sps = 48000 / baud;
    let mut phase = 0.0f64;
    for (bit, mark) in bits.into_iter().enumerate() {
        let f = if mark { 1400.0 } else { 1600.0 };
        for s in &mut samples[at + bit * sps..at + (bit + 1) * sps] {
            phase += std::f64::consts::TAU * f / 48000.0;
            *s = 0.05 * *s + phase.cos() as f32;
        }
    }
}

fn lsb_first(bytes: &[u8]) -> impl Iterator<Item = bool> + '_ {
    bytes
        .iter()
        .flat_map(|b| (0..8).map(move |k| b & (1 << k) != 0))
}

/// A connect header for W9SSJ: a lead bit, then the nine address bytes the
/// decoder rotates out of the stream (sync, call, padding).
fn connect_header() -> Vec<bool> {
    let t = *b"\x55W9SSJ\x0f\x0f\x0f\x0f";
    std::iter::once(false).chain(lsb_first(&t)).collect()
}

/// A 100 Bd data frame carrying `field`.
fn data_frame(field: &[u8; 8]) -> Vec<bool> {
    let mut row = [0u8; 12];
    row[0] = 0x55;
    row[1..9].copy_from_slice(field);
    let crc = crate::receive::crc::Variant::X25.checksum(&row[1..10], false);
    row[10..].copy_from_slice(&crc.to_le_bytes());
    lsb_first(&row).collect()
}

#[test]
fn a_rolling_read_records_its_packet_scans_against_the_request() {
    let base = 8_192;
    let n = 192_000;
    let mut tape = audio(base + n, 23);
    tape.iter_mut().for_each(|s| *s *= 0.02);
    let at = |s: usize| base + s;
    fsk(&mut tape, at(4_800), 100, connect_header());
    fsk(&mut tape, at(49_000), 100, data_frame(b"TRIALROW"));
    fsk(&mut tape, at(96_000), 100, data_frame(b"TRIALROW"));
    let support = range(base as i64, (base + n) as i64);
    let rolling = RxParams::Rolling {
        acquiring: false,
        linked: false,
        mycall: ArrayVec::new(),
        strict: false,
        cs_max_errors: 0,
    };
    let mut rx = P1Rx::new(recording(1 << 18, Tones::Request), Zero).unwrap();
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &tape, 4096);
    rx.submit(&request(RequestId::new(0, 0), support, support, rolling))
        .unwrap();
    let v = verdict(&mut rx);
    let RxOutputs::Rolling(observations) = rx.outputs(v.outputs).unwrap() else {
        panic!("not a rolling verdict");
    };
    assert_eq!(observations[0].kind, ObservationKind::Connect);
    let delivered: Vec<_> = observations
        .iter()
        .filter_map(|o| o.packet.as_ref())
        .map(|p| (p.baud, u8::from(p.inverted), p.start.unwrap()))
        .collect();
    let selected: Vec<_> = v
        .selected
        .iter()
        .map(|k| (k.baud, k.polarity, k.start))
        .collect();
    assert_eq!(selected, delivered);
    // Starts count from the support, not the stream: each scan delivers the
    // frame nearest its hop, the first scan's copy of the second deduplicated.
    let sps = 480;
    assert_eq!(selected.len(), 2);
    for (&(_, _, start), frame) in selected.iter().zip([49_000, 96_000]) {
        assert!((start - frame).abs() < sps, "{start} for {frame}");
    }

    // The connect at hop 0 opens the session; scans then run at every hop
    // past half a second since the last delivery: 1.0 s and 2.0 s deliver,
    // 3.0 s and 3.5 s find nothing (the last too short for any frame).
    let local = &tape[base..];
    let mut expected = Vec::new();
    let _live = work::LiveScope::enter();
    for hi in [48_000, 96_000, 144_000, 168_000] {
        let mut rows = Vec::with_capacity(TRIAL_ROWS_MAX);
        let mut marks = crate::receive::p1_tones::MarkSpace::request(Arithmetic::Scalar);
        trials::recording(&mut rows, || {
            work::complete(p1_packet::rolling_work(
                &local[hi..(hi + 96_000).min(n)],
                &mut marks.at(hi),
                1024,
            ))
            .unwrap()
        });
        let order = |t: &TrialRow| {
            let k = t.key;
            (k.baud, k.pass, k.polarity, k.onset, k.start)
        };
        assert!(rows.windows(2).all(|w| order(&w[0]) < order(&w[1])));
        for baud in [100, 200] {
            for polarity in 0..2 {
                let mut onsets: Vec<_> = rows
                    .iter()
                    .filter(|t| (t.key.baud, t.key.polarity) == (baud, polarity))
                    .map(|t| t.key.onset)
                    .collect();
                onsets.dedup();
                assert!(onsets.iter().copied().eq(0..onsets.len() as u32));
            }
        }
        if hi == 48_000 {
            assert!(rows.iter().any(|t| t.reasons == TRIAL_DEDUP
                && t.key.onset > 0
                && (t.key.start + hi as i64 - 96_000).abs() < sps));
        }
        rows.iter_mut().for_each(|t| t.key.start += hi as i64);
        expected.extend(rows);
    }
    assert_eq!(rx.trials, expected);
    assert_eq!(v.trials.count as usize, expected.len());
    for t in &expected {
        assert_eq!(t.key.pass, 0);
        assert!((0..n as i64).contains(&t.key.start));
        assert_eq!(t.reasons == 0, t.selection == TrialSelection::Selected);
        assert_ne!(t.selection, TrialSelection::DiscardedAfterFirst);
    }
    for reasons in [TRIAL_CRC, TRIAL_DEDUP] {
        assert!(expected.iter().any(|t| t.reasons & reasons != 0));
    }
}

/// Keeps every trial row each digest saw.
#[derive(Clone, Default)]
struct Kept(Rc<RefCell<Vec<Vec<TrialRow>>>>);

impl OutputDigests for Kept {
    async fn digests(&mut self, outputs: Option<&RxOutputs>, trials: TrialRows) -> Digests {
        self.0
            .borrow_mut()
            .push(trials.read(0..trials.len(), <[_]>::to_vec));
        Zero.digests(outputs, trials).await
    }
}

fn polls(k: Option<u32>) -> Option<UnitPolicy> {
    k.map(|k| UnitPolicy::uniform("uniform", NonZeroU32::new(k).unwrap()))
}

/// One read of every kind over a CS at 40,000, and a packet read over noise,
/// which records trial rows.
fn every_kind() -> Vec<(SampleRange, SampleRange, RxParams)> {
    let wide = range(25_200, 61_200);
    vec![
        (
            range(20_100, 56_100),
            range(20_100, 56_100),
            RxParams::Packet,
        ),
        (
            range(20_100, 56_100),
            range(20_150, 56_000),
            RxParams::Profile,
        ),
        (
            range(24_000, 60_000),
            range(24_000, 60_000),
            rolling_params(),
        ),
        (
            range(30_000, 62_000),
            range(30_100, 61_900),
            RxParams::Control { at_s: 0.2 },
        ),
        (wide, range(25_300, 61_000), grid_params()),
        (
            wide,
            wide,
            RxParams::Acquire {
                at_s: 0.1,
                duration_s: 0.12,
                span_s: 0.139,
            },
        ),
        (wide, wide, timing(0.1)),
        (
            range(62_000, 124_000),
            range(62_100, 123_900),
            RxParams::Packet,
        ),
    ]
}

/// Steps the head read to its verdict; the yields on the way.
fn to_verdict(rx: &mut P1Rx, between: &mut dyn FnMut(&mut P1Rx)) -> (RxVerdict, u32) {
    let mut yields = 0;
    loop {
        match rx.step().unwrap() {
            StepOutcome::Verdict(v) => return (v, yields),
            StepOutcome::Yielded => {
                yields += 1;
                between(rx);
            }
            other => panic!("{other:?}"),
        }
    }
}

struct Stepped {
    /// Each verdict, its outputs and the yields before it.
    reads: Vec<(RxVerdict, RxOutputs, u32)>,
    /// The polls [`tally`] saw during each read, when it observes them.
    polls: Vec<u64>,
    rows: Vec<Vec<TrialRow>>,
    totals: WorkCounters,
}

thread_local! {
    static POLLS: Cell<u64> = const { Cell::new(0) };
    static ENDS: RefCell<BTreeSet<(&'static str, u32)>> = const { RefCell::new(BTreeSet::new()) };
}

/// A unit observer counting polls and the checkpoints they ended at.
fn tally(_: usize) {
    POLLS.set(POLLS.get() + 1);
    if let Some(end) = work::unit_end() {
        ENDS.with_borrow_mut(|e| e.insert(end));
    }
}

/// Serves [`every_kind`] in turn on `config`, calling `between` at every
/// yield, and commits each read.
fn stepped(config: Config, between: &mut dyn FnMut(&mut P1Rx)) -> Stepped {
    let tape = with_cs(audio(124_000, 18), 40_000);
    let kept = Kept::default();
    let mut rx = P1Rx::new(config, kept.clone()).unwrap();
    feed(&mut rx, &mut 0, 0, &tape, 128);
    let mut polls = Vec::new();
    let reads = every_kind()
        .into_iter()
        .enumerate()
        .map(|(o, (support, valid, params))| {
            let id = RequestId::new(0, o as u32);
            rx.submit(&request(id, support, valid, params)).unwrap();
            let before = POLLS.get();
            let (v, yields) = to_verdict(&mut rx, between);
            polls.push(POLLS.get() - before);
            let out = rx.outputs(v.outputs).unwrap().clone();
            rx.release(v.outputs);
            rx.commit(v.id).unwrap();
            (v, out, yields)
        })
        .collect();
    let totals = *rx.counters();
    drop(rx);
    Stepped {
        reads,
        polls,
        rows: kept.0.take(),
        totals,
    }
}

#[test]
fn every_grouping_of_polls_delivers_the_unyielded_verdicts() {
    work::observe_units(Some(tally));
    let mut ends = Vec::new();
    for tones in [Tones::Request, Tones::Stream] {
        for rebuild in [false, true] {
            let config = |k| Config {
                rebuild,
                unit_policy: polls(k),
                ..recording(1 << 17, tones)
            };
            // The first session in a thread also builds its FFT plans.
            stepped(config(None), &mut |_| ());
            let whole = stepped(config(None), &mut |_| ());
            assert!(whole.reads.iter().all(|(_, _, yields)| *yields == 0));
            assert!(whole.rows.iter().any(|r| !r.is_empty()));
            ENDS.take();
            for k in [1, 2, 7] {
                let s = stepped(config(Some(k)), &mut |_| ());
                let reads = whole.reads.iter().zip(&s.reads).zip(&s.polls);
                for (((a, oa, _), (b, ob, yields)), &polls) in reads {
                    assert_eq!((a, oa), (b, ob), "{tones:?} rebuild {rebuild} k {k}");
                    // A step groups k polls; preparation, completion and a
                    // stream read's own yields fall inside units S1a counted.
                    assert_eq!(polls.div_ceil(u64::from(k)) - 1, u64::from(*yields));
                    assert_eq!(polls, b.counters.polls);
                    assert!(polls > b.counters.units);
                }
                if tones == Tones::Stream {
                    let units: u64 = s.reads.iter().map(|(v, _, _)| v.counters.units).sum();
                    assert!(s.polls.iter().sum::<u64>() > units, "no yield in a read");
                }
                assert_eq!(whole.rows, s.rows);
                assert_eq!(whole.totals, s.totals);
            }
            ends.push(((tones, rebuild), ENDS.take()));
        }
    }
    work::observe_units(None);
    // Polls end inside the stream bank's reads and, rebuilt, in its refill.
    let banks = |i: usize| -> BTreeSet<_> {
        ends[i]
            .1
            .iter()
            .filter(|(file, _)| file.ends_with("banks.rs"))
            .collect()
    };
    assert_eq!(ends[2].0, (Tones::Stream, false));
    assert!(!banks(2).is_empty());
    assert!(banks(3).is_superset(&banks(2)) && banks(3).len() > banks(2).len());
    assert!(banks(0).is_empty() && banks(1).is_empty());
}

#[test]
fn a_yielded_read_keeps_its_stages_and_hands_the_callers_back() {
    thread_local! {
        static SEEN: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }
    fn observe(stage: usize) {
        SEEN.with_borrow_mut(|s| s.push(stage));
    }
    let seen = |k| {
        work::observe_units(Some(observe));
        stepped(
            Config {
                unit_policy: polls(k),
                ..recording(1 << 17, Tones::Stream)
            },
            &mut |_| {
                assert_eq!(work::stage(), 3);
                assert!(!work::is_live() && !work::is_bounded() && !trials::active());
            },
        );
        work::observe_units(None);
        SEEN.take()
    };
    work::set_stage(3);
    seen(None);
    let whole = seen(None);
    assert_eq!(seen(Some(1)), whole);
    assert!(whole.iter().any(|&s| s != 3));
    assert_eq!(work::stage(), 3);
}

/// Serves [`every_kind`] in turn on `config`: each read's kind, verdict,
/// outputs and the driver polls each of its steps made.
fn step_polls(config: Config) -> Vec<(RxKind, RxVerdict, RxOutputs, Vec<u64>)> {
    let tape = with_cs(audio(124_000, 18), 40_000);
    let mut rx = P1Rx::new(config, Zero).unwrap();
    feed(&mut rx, &mut 0, 0, &tape, 128);
    let mut reads = Vec::new();
    for (o, (support, valid, params)) in every_kind().into_iter().enumerate() {
        let kind = params.kind();
        let id = RequestId::new(0, o as u32);
        rx.submit(&request(id, support, valid, params)).unwrap();
        let mut polls = Vec::new();
        let v = loop {
            let before = rx.counters().polls;
            let outcome = rx.step().unwrap();
            polls.push(rx.counters().polls - before);
            match outcome {
                StepOutcome::Verdict(v) => break v,
                StepOutcome::Yielded => {}
                other => panic!("{other:?}"),
            }
        };
        let out = rx.outputs(v.outputs).unwrap().clone();
        rx.release(v.outputs);
        rx.commit(v.id).unwrap();
        reads.push((kind, v, out, polls));
    }
    reads
}

#[test]
fn a_step_polls_at_most_its_kinds_k_and_delivers_the_unyielded_verdict() {
    let distinct = UnitPolicy {
        id: "distinct",
        k: [1, 2, 3, 5, 8, 13, 21].map(|k| NonZeroU32::new(k).unwrap()),
    };
    for tones in [Tones::Request, Tones::Stream] {
        let config = |p| Config {
            unit_policy: p,
            ..config(1 << 17, tones, 0)
        };
        // The first session in a thread also builds its FFT plans.
        step_polls(config(None));
        let whole = step_polls(config(None));
        for policy in [UnitPolicy::FIXED_KIND_K_V2, distinct] {
            let stepped = step_polls(config(Some(policy)));
            let kinds: BTreeSet<_> = stepped.iter().map(|r| r.0 as usize).collect();
            assert_eq!(kinds.len(), RxKind::ALL.len());
            for ((_, a, oa, _), (kind, b, ob, polls)) in whole.iter().zip(&stepped) {
                assert_eq!((a, oa), (b, ob), "{tones:?} {} {kind:?}", policy.id);
                let k = u64::from(policy.k(*kind).get());
                let (last, yielded) = polls.split_last().unwrap();
                assert!(yielded.iter().all(|&p| p == k), "{kind:?} k {k}");
                assert!((1..=k).contains(last));
                assert_eq!(polls.iter().sum::<u64>(), b.counters.polls);
            }
        }
    }
}

#[test]
fn one_poll_per_step_makes_every_poll_a_step() {
    let reads = step_polls(Config {
        unit_policy: Some(UnitPolicy::ONE_POLL),
        ..config(1 << 17, Tones::Stream, 0)
    });
    for (kind, v, _, polls) in &reads {
        assert!(polls.iter().all(|&p| p == 1), "{kind:?}");
        assert_eq!(polls.len() as u64, v.counters.polls);
        assert!(v.counters.units < v.counters.polls);
    }
}

#[test]
fn ingest_and_eof_between_polls_change_no_read() {
    let tape = with_cs(audio(135_000, 18), 40_000);
    let semantic = |c: &WorkCounters| WorkCounters {
        history_high_water_samples: 0,
        ..*c
    };
    for tones in [Tones::Request, Tones::Stream] {
        for rebuild in [false, true] {
            let config = |k| Config {
                rebuild,
                unit_policy: polls(k),
                ..config(1 << 17, tones, 0)
            };
            stepped(config(None), &mut |_| ());
            let whole = stepped(config(None), &mut |_| ());
            for k in [1, 2, 7] {
                // The receiver's first 124,000 samples took 969 blocks.
                let (mut at, mut seq) = (124_000, 969);
                let interleaved = stepped(config(Some(k)), &mut |rx| {
                    if at < tape.len() {
                        let n = 128.min(tape.len() - at);
                        rx.ingest(
                            &block(seq, at as i64, n, Gap::None, Epochs::default()),
                            &tape[at..at + n],
                        )
                        .unwrap();
                        seq += 1;
                        at += n;
                    } else if at == tape.len() {
                        rx.finish(at as i64).unwrap();
                        at += 1;
                    }
                });
                if k == 1 {
                    assert!(at > tape.len(), "the reads outlasted the tape");
                }
                for ((a, oa, _), (b, ob, _)) in whole.reads.iter().zip(&interleaved.reads) {
                    assert_eq!(oa, ob, "{tones:?} rebuild {rebuild} k {k}");
                    assert_eq!(semantic(&a.counters), semantic(&b.counters));
                }
            }
        }
    }
}

#[test]
fn ingest_refuses_to_overwrite_the_read_in_flight() {
    let tape = with_cs(audio(90_000, 18), 40_000);
    let h = 1 << 16;
    let support = range(20_100, 56_100);
    let one = |k| {
        let mut rx = P1Rx::new(
            Config {
                unit_policy: polls(k),
                ..config(h, Tones::Stream, 0)
            },
            Zero,
        )
        .unwrap();
        let mut seq = 0;
        feed(&mut rx, &mut seq, 0, &tape[..62_000], 128);
        rx.submit(&packet_request(0, support)).unwrap();
        (rx, seq)
    };
    let (mut whole, _) = one(None);
    let expected = verdict(&mut whole);
    let (mut rx, mut seq) = one(Some(1));
    assert_eq!(rx.step().unwrap(), StepOutcome::Yielded);
    let mut at = 62_000;
    let refused = loop {
        let b = block(seq, at, 128, Gap::None, Epochs::default());
        match rx.ingest(&b, &tape[at as usize..at as usize + 128]) {
            Ok(r) => assert!(r.retired_floor <= support.begin()),
            Err(f) => break f,
        }
        seq += 1;
        at += 128;
    };
    assert_eq!(refused, RxFault::Capacity);
    let last = support.begin() + i64::from(h);
    assert!(at <= last && last < at + 128);
    let (v, _) = to_verdict(&mut rx, &mut |_| ());
    assert_eq!(rx.outputs(v.outputs), whole.outputs(expected.outputs));
}

/// A packet read stepped once, then `between`, then to its verdict.
fn packet_across(
    rx: &mut P1Rx,
    o: u32,
    support: SampleRange,
    between: impl FnOnce(&mut P1Rx),
) -> RxVerdict {
    rx.submit(&packet_request(o, support)).unwrap();
    assert_eq!(rx.step().unwrap(), StepOutcome::Yielded);
    between(rx);
    to_verdict(rx, &mut |_| ()).0
}

#[test]
fn memory_changes_between_polls_leave_a_yielded_packet_on_its_snapshot() {
    let tape = audio(60_000, 4);
    let support = range(0, 60_000);
    let new = || {
        let mut rx = P1Rx::new(
            Config {
                unit_policy: polls(Some(1)),
                ..config(96_000, Tones::Request, 0)
            },
            Zero,
        )
        .unwrap();
        feed(&mut rx, &mut 0, 0, &tape, 4096);
        rx
    };
    let fresh = proposed(&PacketMemory::default(), &tape);
    // A clear between polls: the read proposes against the memory it began
    // with, so its commit is stale and the cleared state stands.
    let mut rx = new();
    let v = packet_across(&mut rx, 0, support, |rx| {
        rx.clear_memory().unwrap();
        assert_eq!(rx.state().memory_version, 1);
    });
    let Some(RxOutputs::Packet { memory_version, .. }) = rx.outputs(v.outputs) else {
        panic!("packet outputs")
    };
    assert_eq!(*memory_version, 1);
    assert_eq!(rx.commit(v.id), Err(RxFault::Stale));
    assert_eq!(
        (&rx.state().memory, rx.state().memory_version),
        (&PacketMemory::default(), 1)
    );
    // An earlier proposal committed between polls changes the live memory
    // only; the later read still proposes from the empty memory.
    let mut rx = new();
    let a = packet_across(&mut rx, 0, support, |_| ());
    let before = rx.outputs(a.outputs).cloned();
    let b = packet_across(&mut rx, 1, support, |rx| {
        rx.commit(a.id).unwrap();
        assert_eq!(rx.state().memory, fresh);
    });
    assert_eq!(rx.outputs(b.outputs).cloned(), before);
    assert_eq!(rx.commit(b.id), Err(RxFault::Stale));
    assert_eq!((&rx.state().memory, rx.state().memory_version), (&fresh, 1));
}

#[test]
fn a_cancelled_read_in_flight_ends_once_and_frees_its_slot_and_blocks() {
    let tape = with_cs(audio(90_000, 18), 40_000);
    let support = range(20_100, 56_100);
    let config = |k| Config {
        slots: 2,
        hann_cache_blocks: p1_hann::BLOCKS as u32,
        unit_policy: polls(k),
        ..config(1 << 17, Tones::Stream, 0)
    };
    let ids: Vec<_> = (0..3).map(|o| RequestId::new(0, o)).collect();
    let profile = |o: usize| request(ids[o], support, support, RxParams::Profile);
    let mut whole = P1Rx::new(config(None), Zero).unwrap();
    feed(&mut whole, &mut 0, 0, &tape[..62_000], 128);
    whole.submit(&profile(0)).unwrap();
    let expected = verdict(&mut whole);
    let expected = whole.outputs(expected.outputs).unwrap().clone();

    let mut rx = P1Rx::new(config(Some(1)), Zero).unwrap();
    feed(&mut rx, &mut 0, 0, &tape[..62_000], 128);
    let before = rx.counters().units;
    rx.submit(&profile(0)).unwrap();
    // Past the support's copy, fifty units into the profile.
    let prepared = (support.len() as usize).div_ceil(CHUNK);
    for _ in 0..prepared + 50 {
        assert_eq!(rx.step().unwrap(), StepOutcome::Yielded);
    }
    rx.submit(&profile(1)).unwrap();
    // The read in flight holds a request slot and is not yet disposable.
    assert_eq!(rx.submit(&profile(2)), Err(RxFault::Capacity));
    assert_eq!(
        rx.commit(ids[0]),
        Err(RxFault::NotDisposable { id: ids[0] })
    );
    let d = rx.cancel(ids[0]).unwrap();
    assert_eq!((d.seq, d.kind), (0, DispositionKind::Cancelled));
    assert_eq!(
        rx.cancel(ids[0]),
        Err(RxFault::NotDisposable { id: ids[0] })
    );
    assert_eq!(rx.counters().units - before, 50);
    // Its verdict holds the head until the next step delivers it.
    assert_eq!(rx.submit(&profile(2)), Err(RxFault::Capacity));
    let c = verdict(&mut rx);
    assert_eq!((c.seq, c.id, c.status), (0, ids[0], RxStatus::Cancelled));
    assert_eq!(c.counters.units, 50);
    assert_eq!(c.counters.polls, prepared as u64 + 51);
    assert_eq!(rx.counters().units - before, 50);
    assert_eq!(rx.outputs(c.outputs), None);
    rx.release(c.outputs);
    assert_eq!(
        rx.commit(ids[0]),
        Err(RxFault::NotDisposable { id: ids[0] })
    );
    // A pin the cancelled read leaked would refuse this profile as Capacity.
    let (next, _) = to_verdict(&mut rx, &mut |_| ());
    assert_eq!((next.seq, next.id), (1, ids[1]));
    assert_eq!(rx.outputs(next.outputs), Some(&expected));
    rx.submit(&profile(2)).unwrap();
}

#[test]
fn reset_aborts_the_read_in_flight_between_older_and_newer_requests() {
    let tape = with_cs(audio(90_000, 18), 40_000);
    let mut rx = P1Rx::new(
        Config {
            unit_policy: polls(Some(1)),
            ..config(1 << 17, Tones::Stream, 0)
        },
        Zero,
    )
    .unwrap();
    let mut seq = 0;
    feed(&mut rx, &mut seq, 0, &tape[..62_000], 128);
    let ids: Vec<_> = (0..3).map(|o| RequestId::new(0, o)).collect();
    let wide = range(25_200, 61_200);
    rx.submit(&request(ids[0], wide, wide, timing(0.1)))
        .unwrap();
    let (done, _) = to_verdict(&mut rx, &mut |_| ());
    rx.submit(&packet_request(1, range(20_100, 56_100)))
        .unwrap();
    rx.submit(&request(ids[2], wide, wide, timing(0.1)))
        .unwrap();
    assert_eq!(rx.step().unwrap(), StepOutcome::Yielded);
    // Its abort is one poll that runs no unit, the whole of reset's cleanup.
    let before = *rx.counters();
    rx.reset(1, 62_000).unwrap();
    assert_eq!(rx.counters().polls - before.polls, 1);
    assert_eq!(rx.counters().units, before.units);
    let mut out = [Disposition {
        seq: 0,
        id: ids[0],
        kind: DispositionKind::Committed,
    }; 4];
    assert_eq!(rx.drain_dispositions(&mut out), 3);
    let drained: Vec<_> = out[..3].iter().map(|d| (d.seq, d.id, d.kind)).collect();
    let cancelled = DispositionKind::Cancelled;
    assert_eq!(
        drained,
        [
            (0, ids[0], cancelled),
            (1, ids[1], cancelled),
            (2, ids[2], cancelled)
        ]
    );
    assert_eq!(rx.step().unwrap(), StepOutcome::Idle);
    assert!(rx.outputs(done.outputs).is_some());
    // A cancelled read's pending verdict is suppressed, with no second
    // disposition and no verdict seq.
    feed(&mut rx, &mut seq, 62_000, &tape[62_000..], 128);
    let fresh = range(62_000, 90_000);
    let id = RequestId::new(1, 0);
    rx.submit(&request(id, fresh, fresh, RxParams::Profile))
        .unwrap();
    assert_eq!(rx.step().unwrap(), StepOutcome::Yielded);
    assert_eq!(rx.cancel(id).unwrap().seq, 3);
    rx.reset(2, 90_000).unwrap();
    assert_eq!(rx.drain_dispositions(&mut out), 0);
    assert_eq!(rx.step().unwrap(), StepOutcome::Idle);
    feed(&mut rx, &mut seq, 90_000, &audio(12_000, 19), 128);
    let r = range(90_000, 102_000);
    rx.submit(&request(RequestId::new(2, 0), r, r, timing(0.05)))
        .unwrap();
    let (v, _) = to_verdict(&mut rx, &mut |_| ());
    assert_eq!((v.seq, v.status), (1, RxStatus::Complete));
}

#[test]
fn a_held_arena_refuses_and_a_dropped_profile_releases_its_blocks() {
    let tape = audio(40_000, 18003);
    let mut history = History::new(64 * 1024, 0);
    history
        .ingest(
            &block(0, 0, tape.len(), Gap::None, Epochs::default()),
            &tape,
            i64::MAX,
        )
        .unwrap();
    let history = RefCell::new(history);
    let arena = work::complete(HannArena::new_work(p1_hann::BLOCKS, 64 * 1024)).unwrap();
    let support = span(range(0, 30_000));
    let profile =
        |generation, w| arena.profile_work(&history, generation, 0, 30_000, support, 0, w);
    let mut w: [HannWork; 3] = Default::default();
    let [wa, wb, wc] = &mut w;
    {
        let mut first = std::pin::pin!(profile(0, wa));
        let mut cx = Context::from_waker(Waker::noop());
        for _ in 0..200 {
            assert!(first.as_mut().poll(&mut cx).is_pending());
        }
        assert_eq!(work::complete(profile(1, wb)).err(), Some(banks::HELD));
    }
    let p = work::complete(profile(1, wc)).unwrap();
    assert_eq!(p.p1, local_profile(&tape[..30_000]).p1);
}

/// The synchronous wrappers that run a kernel to completion, by file and
/// function (S1b design §2.2): each wraps a `_work` form, which is all the
/// served kinds reach. A new completing site has to join this audit.
const WRAPPERS: &[(&str, &[&str])] = &[
    ("analytic.rs", &["filtfilt", "unwrap", "moving_average"]),
    ("p1_call_scan.rs", &["line_offset", "search"]),
    (
        "p1_connect.rs",
        &["decode", "call_b_frames", "scan", "merge"],
    ),
    ("p1_control.rs", &["anchored", "read"]),
    ("p1_decision.rs", &["expected"]),
    ("p1_grid.rs", &["read"]),
    ("p1_hann.rs", &["new", "push", "profile"]),
    ("p1_memory.rs", &["packet_softs"]),
    (
        "p1_packet.rs",
        &["prepare", "select", "rolling", "expected"],
    ),
    (
        "p1_profile.rs",
        &["fsk", "half_height", "runs", "reply_tones", "reply"],
    ),
    ("p1_rolling.rs", &["complete", "step", "new"]),
    (
        "p1_tones.rs",
        &["with_arithmetic", "push", "read", "read_variant"],
    ),
    (
        "p2_markers.rs",
        &["bin_phasors", "bin_differentials", "find_markers"],
    ),
];

#[test]
fn only_audited_synchronous_wrappers_run_a_kernel_to_completion() {
    let sources = [
        ("analytic.rs", include_str!("../receive/analytic.rs")),
        (
            "p1_call_scan.rs",
            include_str!("../receive/p1_call_scan.rs"),
        ),
        ("p1_connect.rs", include_str!("../receive/p1_connect.rs")),
        ("p1_control.rs", include_str!("../receive/p1_control.rs")),
        ("p1_decision.rs", include_str!("../receive/p1_decision.rs")),
        ("p1_grid.rs", include_str!("../receive/p1_grid.rs")),
        ("p1_hann.rs", include_str!("../receive/p1_hann.rs")),
        ("p1_memory.rs", include_str!("../receive/p1_memory.rs")),
        ("p1_packet.rs", include_str!("../receive/p1_packet.rs")),
        ("p1_profile.rs", include_str!("../receive/p1_profile.rs")),
        ("p1_rolling.rs", include_str!("../receive/p1_rolling.rs")),
        ("p1_tones.rs", include_str!("../receive/p1_tones.rs")),
        ("p2_markers.rs", include_str!("../receive/p2_markers.rs")),
        ("p1_acquire.rs", include_str!("../receive/p1_acquire.rs")),
        ("spectral.rs", include_str!("../receive/spectral.rs")),
        ("mod.rs", include_str!("mod.rs")),
        ("serve.rs", include_str!("serve.rs")),
        ("banks.rs", include_str!("banks.rs")),
        ("history.rs", include_str!("history.rs")),
    ];
    let mut found: Vec<(&str, Vec<&str>)> = Vec::new();
    for (file, source) in sources {
        let served = source.split("#[cfg(test)]\nmod tests").next().unwrap();
        let mut current = ("", false);
        let mut names = Vec::new();
        for line in served.lines() {
            let code = line.trim_start();
            if let Some(at) = code.find("fn ") {
                let head = &code[..at];
                if !code.starts_with("//") && (head.is_empty() || head.ends_with(' ')) {
                    let name = code[at + 3..].split(['(', '<']).next().unwrap();
                    current = (name, head.contains("async"));
                }
            }
            if code.contains("work::complete(") {
                assert!(!current.1, "{file}: async {} completes a kernel", current.0);
                names.push(current.0);
            }
        }
        names.dedup();
        if !names.is_empty() {
            found.push((file, names));
        }
    }
    let expected: Vec<(&str, Vec<&str>)> = WRAPPERS.iter().map(|(f, n)| (*f, n.to_vec())).collect();
    assert_eq!(found, expected);
    // The driver calls `run` only for construction and ingest.
    let calls = include_str!("mod.rs")
        .lines()
        .filter(|l| l.contains("run(") && !l.contains("fn run"))
        .count();
    assert_eq!(calls, 3);
}

#[test]
fn completing_a_kernel_inside_a_resumable_poll_fails() {
    let completed = std::panic::catch_unwind(|| {
        let _poll = work::Resumable::enter();
        work::complete(async {})
    });
    assert!(completed.is_err());
    let ran = std::panic::catch_unwind(|| {
        let _poll = work::Resumable::enter();
        run(async {})
    });
    assert!(ran.is_err());
    // Each guard hands the caller's state back, unwinding included.
    work::complete(async {});
    run(async {});
}
