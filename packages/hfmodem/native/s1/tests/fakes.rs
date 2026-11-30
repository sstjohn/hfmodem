// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
mod common;
use common::*;
use hfmodem_engine::boundary::*;
use hfmodem_s1::{
    digest::{sha256, waveform_id},
    fake::{
        capture::{self, TapeCapture, WavError, read_wav},
        clock::{self, ClockError},
        key::{self, Generations, LogKeySink},
        output::{self, LogOutputSink},
        plans::{PlanBook, PlanError},
    },
};

#[test]
fn clock_faults_and_host_time() {
    let mut c = clocks();
    assert_eq!(c.clock(), ClockId(2));
    assert_eq!(c.now(), MonoNs(0));
    c.set_host(MonoNs(0)).unwrap();
    c.set_host(MonoNs(10)).unwrap();
    assert_eq!(
        c.set_host(MonoNs(9)),
        Err(ClockError::Backward {
            now: MonoNs(10),
            to: MonoNs(9)
        })
    );
    let at = 48000;
    let before = c.map().to_ns(at).unwrap();
    c.apply(
        1,
        at,
        &clock::Fault::Drift {
            ppm: Rational::integer(100),
        },
    )
    .unwrap();
    assert_eq!(c.map().epochs.mapping, 1);
    assert_eq!(c.map().to_ns(at), Ok(before));
    assert_eq!(c.map().to_ns(at - 1), Err(ArithmeticFault::OutsideMap));
    assert_eq!(c.map().rate, Rational::new(48000 * 10001, 10000).unwrap());
    assert_eq!(
        c.map().to_ns(at + 48000),
        Ok(MonoNs(
            before.0 + (48000i128 * 1_000_000_000 * 10000 / (48000 * 10001)) as i64
        ))
    );
    let rate = c.map().rate;
    let at = at + 48000;
    let before = c.map().to_ns(at).unwrap();
    c.apply(2, at, &clock::Fault::EpochChange).unwrap();
    assert_eq!(c.map().rate, rate);
    assert_eq!(c.map().epochs.mapping, 2);
    assert_eq!(c.map().to_ns(at), Ok(before));
    assert_eq!(c.map().to_ns(at - 1), Err(ArithmeticFault::OutsideMap));
    c.apply(3, at, &clock::Fault::Suspend { host_ns: 1234 })
        .unwrap();
    assert_eq!(c.now(), MonoNs(1244));
    assert_eq!(c.map().origin_ns, MonoNs(before.0 + 1234));
    assert_eq!(c.map().epochs.mapping, 3);
    assert_eq!(c.map().rate, rate);
    c.apply(4, at, &clock::Fault::Uncertainty { ns: 17 })
        .unwrap();
    assert_eq!(c.map().uncertainty_ns, 17);
    assert_eq!(c.faults_seen(), &[1, 2, 3, 4]);
}

#[test]
fn sample_mapping_matches_independent_floor_for_random_rates() {
    let mut rng = Rng(13);
    for _ in 0..512 {
        let mut m = map();
        m.rate = Rational::new(
            (rng.next() % 100000 + 1) as i64,
            (rng.next() % 100 + 1) as u32,
        )
        .unwrap();
        m.origin_sample = (rng.next() % 2000) as i64 - 1000;
        m.origin_ns = MonoNs((rng.next() % 2000) as i64 - 1000);
        let a = (rng.next() % 20000) as i64 - 10000;
        let b = a + (rng.next() % 10000) as i64;
        for sample in [a, b] {
            let n = i128::from(sample - m.origin_sample) * 1_000_000_000 * i128::from(m.rate.den());
            let d = i128::from(m.rate.num());
            let q = n / d;
            let floor = if n % d < 0 { q - 1 } else { q };
            assert_eq!(
                m.to_ns(sample).unwrap().0,
                i64::try_from(i128::from(m.origin_ns.0) + floor).unwrap()
            );
        }
        assert!(m.to_ns(a).unwrap() <= m.to_ns(b).unwrap());
    }
}

fn block(t: &mut TapeCapture, out: &mut [f32]) -> CaptureBlock {
    match t.poll(MonoNs(i64::MAX), out) {
        CapturePoll::Block(b) => b,
        p => panic!("{p:?}"),
    }
}

#[test]
fn wav_format_digest_and_all_i16_values() {
    let samples = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
    let b = wav(&samples, 1, 48000, 16);
    let (pcm, ch) = read_wav(&b).unwrap();
    assert_eq!(ch, 1);
    for (x, y) in samples.iter().zip(pcm) {
        assert_eq!(y, *x as f32 / 32768.0);
        assert_eq!(f64::from(y), f64::from(*x) / 32768.0);
    }
    for b in [wav(&[1], 2, 44100, 16), wav(&[1], 2, 48000, 24)] {
        assert!(matches!(
            TapeCapture::open(&b, sha256(&b), clocks(), StreamId(1)),
            Err(WavError::Unsupported)
        ));
    }
    let mut t = TapeCapture::open(&b, Digest([0; 32]), clocks(), StreamId(1)).unwrap();
    let mut out = [0.; 128];
    for _ in 0..2 {
        assert_eq!(
            t.poll(MonoNs(i64::MAX), &mut out),
            CapturePoll::Refused(CaptureFault::TapeMismatch)
        );
    }
}

#[test]
fn capture_blocks_and_latched_refusal() {
    let samples = (0..400).collect::<Vec<i16>>();
    let mut t = tape(&samples);
    let mut out = [0.; 256];
    for seq in 0..3 {
        let b = block(&mut t, &mut out);
        assert_eq!(
            (b.block_seq, b.sample_begin, b.frame_count),
            (seq, seq as i64 * 128, 128)
        );
        assert_eq!(
            (b.channel, b.source_channels, b.format),
            (0, 2, SampleFormat::I16)
        );
        for (j, &x) in out[..128].iter().enumerate() {
            assert_eq!(x, samples[seq as usize * 128 + j] as f32 / 32768.0);
        }
    }
    assert_eq!(block(&mut t, &mut out).frame_count, 16);
    for _ in 0..2 {
        assert_eq!(
            t.poll(MonoNs(i64::MAX), &mut out),
            CapturePoll::Eof { final_sample: 400 }
        );
    }
    let mut t = tape(&samples);
    t.push_block(3);
    t.push_block(7);
    assert_eq!(block(&mut t, &mut out).frame_count, 3);
    assert_eq!(block(&mut t, &mut out).frame_count, 7);
    assert_eq!(block(&mut t, &mut out).frame_count, 128);
    let mut t = tape(&samples);
    t.push_block(257);
    assert_eq!(
        t.poll(MonoNs(i64::MAX), &mut out),
        CapturePoll::Refused(CaptureFault::BlockExceedsBuffer)
    );
    t.push_block(1);
    assert_eq!(
        t.poll(MonoNs(i64::MAX), &mut [0.; 512]),
        CapturePoll::Refused(CaptureFault::BlockExceedsBuffer)
    );
    let mut t = tape(&samples);
    t.push_block(9);
    t.apply(7, &capture::Fault::Blocks { frames: vec![2, 4] });
    for size in [2, 4, 9] {
        assert_eq!(block(&mut t, &mut out).frame_count, size);
    }
    assert_eq!(t.faults_seen(), &[7]);
}

#[test]
fn future_stamps_and_uncertainty_are_capture_metadata() {
    let samples = vec![1; 400];
    let mut clean = tape(&samples);
    let mut t = tape(&samples);
    let mut out = [0.; 128];
    t.clocks_mut()
        .apply(1, 0, &clock::Fault::FutureStamp { ns: 1_000_000 })
        .unwrap();
    t.clocks_mut()
        .apply(2, 0, &clock::Fault::Uncertainty { ns: 33 })
        .unwrap();
    assert_eq!(t.clocks().faults_seen(), &[2]);
    for i in 0..2 {
        let b = block(&mut t, &mut out);
        let c = block(&mut clean, &mut out);
        let shift = if i == 0 { 1_000_000 } else { 0 };
        assert_eq!(
            b.adc_begin_ns,
            Some(MonoNs(c.adc_begin_ns.unwrap().0 + shift))
        );
        assert_eq!(b.adc_end_ns, Some(MonoNs(c.adc_end_ns.unwrap().0 + shift)));
        assert_eq!(b.callback_entry_ns, c.callback_entry_ns);
        assert_eq!(b.delivery_publish_ns, c.delivery_publish_ns);
        assert_eq!(b.capture_uncertainty_ns, Some(33));
    }
    assert_eq!(t.clocks().faults_seen(), &[2, 1]);
}

#[test]
fn capture_delay_changes_only_publication() {
    let samples = (0..300).collect::<Vec<i16>>();
    let mut clean = tape(&samples);
    let mut delayed = tape(&samples);
    let mut a = [0.; 128];
    let mut b = [0.; 128];
    delayed.apply(
        8,
        &capture::Fault::Delay {
            block_seq: 0,
            ns: 1000,
        },
    );
    let c = block(&mut clean, &mut a);
    let publish = MonoNs(c.callback_entry_ns.0 + 1000);
    for now in [MonoNs(0), MonoNs(publish.0 - 1)] {
        assert_eq!(
            delayed.poll(now, &mut b),
            CapturePoll::Pending { next: publish }
        );
        assert!(delayed.faults_seen().is_empty());
    }
    let CapturePoll::Block(mut d) = delayed.poll(publish, &mut b) else {
        panic!()
    };
    assert_eq!(a, b);
    assert_eq!(d.delivery_publish_ns, publish);
    d.delivery_publish_ns = c.delivery_publish_ns;
    assert_eq!(d, c);
    assert_eq!(delayed.faults_seen(), &[8]);
    assert_eq!(block(&mut delayed, &mut b), block(&mut clean, &mut a));
    assert_eq!(a, b);
}

#[test]
fn capture_gaps_and_early_eof() {
    let samples = (0..400).collect::<Vec<i16>>();
    let mut out = [0.; 128];
    let mut t = tape(&samples);
    t.apply(
        1,
        &capture::Fault::Overwrite {
            range: range(50, 80),
        },
    );
    let b = block(&mut t, &mut out);
    assert_eq!((b.sample_begin, b.frame_count), (0, 50));
    let b = block(&mut t, &mut out);
    assert_eq!((b.sample_begin, b.gap_before), (80, Gap::Known(30)));
    assert_eq!(out[0], 80.0 / 32768.0);
    assert_eq!(t.faults_seen(), &[1]);
    let mut t = tape(&samples);
    let b = block(&mut t, &mut out);
    let end = b.sample_begin + i64::from(b.frame_count);
    t.apply(
        2,
        &capture::Fault::UnknownGap {
            lost: 17,
            uncertainty_samples: 9,
        },
    );
    let b = block(&mut t, &mut out);
    assert_eq!(b.sample_begin, end);
    assert_eq!(b.epochs.loss, 1);
    assert_eq!(
        b.gap_before,
        Gap::Unknown {
            uncertainty_samples: 9
        }
    );
    assert_eq!(out[0], (end + 17) as f32 / 32768.0);
    assert_eq!(t.faults_seen(), &[2]);
    let b = block(&mut t, &mut out);
    assert_eq!(b.gap_before, Gap::None);
    assert_eq!(b.epochs.loss, 1);
    let mut t = tape(&samples);
    t.apply(3, &capture::Fault::Eof { final_sample: 150 });
    assert_eq!(block(&mut t, &mut out).frame_count, 128);
    assert_eq!(block(&mut t, &mut out).frame_count, 22);
    for _ in 0..2 {
        assert_eq!(
            t.poll(MonoNs(i64::MAX), &mut out),
            CapturePoll::Eof { final_sample: 150 }
        );
    }
    assert_eq!(t.faults_seen(), &[3]);
}

#[test]
fn random_capture_partitions_preserve_channel_zero() {
    let mut rng = Rng(62);
    for _ in 0..512 {
        let n = (rng.next() % 1024 + 1) as usize;
        let samples = (0..n).map(|_| rng.next() as i16).collect::<Vec<_>>();
        let mut t = tape(&samples);
        for _ in 0..(n / 8 + 1) {
            t.push_block((rng.next() % 128 + 1) as u32);
        }
        let mut out = [0.; 128];
        let mut all = Vec::new();
        let mut end = 0;
        let mut seq = 0;
        loop {
            match t.poll(MonoNs(i64::MAX), &mut out) {
                CapturePoll::Block(b) => {
                    assert_eq!(b.sample_begin, end);
                    assert_eq!(b.block_seq, seq);
                    end += i64::from(b.frame_count);
                    seq += 1;
                    all.extend_from_slice(&out[..b.frame_count as usize]);
                }
                CapturePoll::Eof { final_sample } => {
                    assert_eq!(final_sample, n as i64);
                    break;
                }
                p => panic!("{p:?}"),
            }
        }
        assert_eq!(
            all,
            samples
                .iter()
                .map(|&x| x as f32 / 32768.0)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn plan_book_preserves_reference_order_and_checks_assets() {
    let (r, c, pcm) = plans();
    let mut r2 = r;
    r2.plan_id = 1;
    let book = PlanBook::new([r, r2], [c], [pcm.clone()]).unwrap();
    assert_eq!(book.rows(&c.0, c.1), &[r, r2]);
    assert_eq!(book.default_capsule(&c.0, c.1), Some(&c.2));
    assert_eq!(book.pcm(&r.waveform), Some(pcm.as_slice()));
    let mut unknown = c.0;
    unknown.session_id = 0;
    assert!(book.rows(&unknown, 2).is_empty());
    assert_eq!(book.default_capsule(&unknown, 2), None);
    assert_eq!(book.pcm(&WaveformId(Digest([0; 32]))), None);
    assert!(matches!(
        PlanBook::new(vec![r; 33], [c], [pcm.clone()]),
        Err(PlanError::Capacity { .. })
    ));
    assert!(matches!(PlanBook::new([r],[c],[]),Err(PlanError::MissingPcm(w)) if w==r.waveform));
    let mut wrong = r;
    wrong.frames += 1;
    assert!(
        matches!(PlanBook::new([wrong],[c],[pcm.clone()]),Err(PlanError::FrameMismatch(w)) if w==r.waveform)
    );
    let mut wrong_c = c;
    wrong_c.2.frames += 1;
    assert!(
        matches!(PlanBook::new([],[wrong_c],[pcm.clone()]),Err(PlanError::FrameMismatch(w)) if w==r.waveform)
    );
    assert!(matches!(
        PlanBook::new([r], [], [pcm.clone()]),
        Err(PlanError::MissingCapsule { .. })
    ));
    assert!(matches!(
        PlanBook::new([r], [c, c], [pcm]),
        Err(PlanError::DuplicateCapsule { .. })
    ));
}

fn emission(pcm: &[f32], start: i64) -> Emission<'_> {
    Emission {
        emission_id: EmissionId {
            opportunity_id: opportunity(),
            attempt: 0,
        },
        waveform: waveform_id(pcm),
        pcm,
        sample_start: start,
        clock: map().clock,
        epochs: map().epochs,
    }
}

#[test]
fn clean_output_waveform_and_stale_checks() {
    let mut sink = LogOutputSink::new(map());
    let pcm = [0.5, -0.5, 0.];
    let e = emission(&pcm, 100);
    sink.submit(&e).unwrap();
    let end = 103;
    let ns = map().to_ns(end).unwrap();
    assert_eq!(sink.log()[0].start_offset, 0);
    assert!(sink.log()[0].waveform_matches);
    assert_eq!(sink.log()[0].pcm, e.waveform);
    assert_eq!(sink.poll(MonoNs(ns.0 - 1)), None);
    let s = sink.poll(ns).unwrap();
    assert_eq!((s.seq, s.reached_sample, s.dac_ns), (0, end, Some(ns)));
    assert_eq!(s.flags, DacFlags::empty());
    assert_eq!(s.uncertainty_ns, Some(0));
    assert_eq!(sink.poll(ns), None);
    sink.submit(&e).unwrap();
    assert_eq!(sink.poll(ns).unwrap().seq, 1);
    let mut wrong = e;
    wrong.waveform = WaveformId(Digest([0; 32]));
    assert_eq!(sink.submit(&wrong), Err(OutputFault::WaveformMismatch));
    assert!(!sink.log().last().unwrap().waveform_matches);
    for i in 0..3 {
        let mut stale = e;
        match i {
            0 => stale.clock = ClockId(99),
            1 => stale.epochs.mapping += 1,
            _ => stale.epochs.loss += 1,
        };
        assert_eq!(sink.submit(&stale), Err(OutputFault::Stale));
    }
    let mut m = map();
    m.clock = ClockId(99);
    sink.set_map(m);
    assert_eq!(sink.submit(&e), Err(OutputFault::Stale));
}

#[test]
fn output_faults_are_scripted_and_reported() {
    let pcm = [0.5; 10];
    let e = emission(&pcm, 100);
    let cases = [
        (output::Fault::Underrun { at: 104 }, DacFlags::UNDERRUN, 104),
        (
            output::Fault::ShortWrite { frames: 3 },
            DacFlags::SHORT_WRITE,
            103,
        ),
        (output::Fault::MappingLoss, DacFlags::MAPPING_LOST, 110),
        (
            output::Fault::EndpointDeath,
            DacFlags::ENDPOINT_DEAD | DacFlags::TERMINAL,
            100,
        ),
    ];
    for (fault, flag, reached) in cases {
        let mut sink = LogOutputSink::new(map());
        sink.apply(7, fault);
        sink.submit(&e).unwrap();
        let s = if matches!(
            fault,
            output::Fault::MappingLoss | output::Fault::EndpointDeath
        ) {
            sink.poll(MonoNs(i64::MIN)).unwrap()
        } else {
            sink.poll(MonoNs(i64::MAX)).unwrap()
        };
        assert_eq!(s.flags, flag);
        assert_eq!(s.reached_sample, reached);
        if matches!(
            fault,
            output::Fault::MappingLoss | output::Fault::EndpointDeath
        ) {
            assert_eq!(s.dac_ns, None);
        } else {
            assert_eq!(s.dac_ns, Some(map().to_ns(reached).unwrap()));
        }
        assert_eq!(sink.faults_seen(), &[7]);
        if fault == output::Fault::EndpointDeath {
            assert_eq!(sink.submit(&e), Err(OutputFault::EndpointDead));
        }
    }
    let mut sink = LogOutputSink::new(map());
    sink.apply(8, output::Fault::Underrun { at: 204 });
    sink.submit(&e).unwrap();
    assert!(sink.poll(MonoNs(i64::MAX)).unwrap().flags == DacFlags::empty());
    assert!(sink.faults_seen().is_empty());
    sink.submit(&emission(&pcm, 200)).unwrap();
    let s = sink.poll(MonoNs(i64::MAX)).unwrap();
    assert_eq!(s.reached_sample, 204);
    assert_eq!(s.flags, DacFlags::UNDERRUN);
    assert_eq!(sink.faults_seen(), &[8]);
    for ns in [1, 20833, 20834, 1_234_567, -1, -20834] {
        let mut sink = LogOutputSink::new(map());
        sink.apply(9, output::Fault::Latency { ns });
        sink.submit(&e).unwrap();
        let expected = (i128::from(ns) * 48000).div_euclid(1_000_000_000) as i64;
        assert_eq!(sink.log()[0].start_offset, expected, "latency {ns}");
        let when = MonoNs(map().to_ns(110).unwrap().0 + ns);
        assert_eq!(sink.poll(MonoNs(when.0 - 1)), None);
        assert_eq!(sink.poll(when).unwrap().dac_ns, Some(when));
        assert_eq!(sink.faults_seen(), &[9]);
    }
}

fn generations() -> Generations {
    Generations {
        authority_gen: 1,
        config_gen: 2,
        clock: map().clock,
        epochs: map().epochs,
    }
}

fn key_sink() -> LogKeySink {
    LogKeySink::new(10, generations())
}

fn plan() -> KeyPlan {
    KeyPlan {
        authority_gen: 1,
        config_gen: 2,
        slot: Slot::new(0).unwrap(),
        plan_seq: 0,
        clock: map().clock,
        epochs: map().epochs,
        samples: range(0, 3),
        k_ns: MonoNs(100),
        u_ns: MonoNs(200),
        c_ns: MonoNs(300),
        uncertainty_ns: 0,
        waveform: waveform_id(&[0.; 3]),
    }
}

fn records(s: &mut LogKeySink) -> Vec<KeyRecord> {
    let blank = KeyRecord {
        seq: 0,
        plan_seq: 0,
        at: MonoNs(0),
        kind: KeyRecordKind::Pending,
    };
    let mut out = [blank; 1];
    let mut all = Vec::new();
    loop {
        let n = s.drain(&mut out);
        if n == 0 {
            break;
        }
        all.extend_from_slice(&out[..n]);
    }
    all
}

fn kinds(s: &mut LogKeySink) -> Vec<KeyRecordKind> {
    records(s).into_iter().map(|r| r.kind).collect()
}

#[test]
fn key_accept_log_drain_and_sequences() {
    let mut sink = key_sink();
    let p = plan();
    sink.publish(MonoNs(0), &p);
    sink.advance(MonoNs(99));
    let r = records(&mut sink);
    assert_eq!(r.len(), 1);
    assert_eq!((r[0].seq, r[0].kind), (0, KeyRecordKind::Accepted));
    sink.advance(MonoNs(100));
    let r = records(&mut sink);
    assert_eq!(r.len(), 1);
    assert_eq!(
        (r[0].seq, r[0].at, r[0].kind),
        (
            1,
            MonoNs(100),
            KeyRecordKind::Logged {
                k: p.k_ns,
                u: p.u_ns,
                c: p.c_ns
            }
        )
    );
    sink.advance(MonoNs(300));
    assert!(records(&mut sink).is_empty());
    sink.ack(p.slot, 0).unwrap();
    assert_eq!(sink.ack(p.slot, 0), Err(RefuseReason::OutOfOrder));
    let mut sink = key_sink();
    for slot in 0..4 {
        let mut p = plan();
        p.slot = Slot::new(slot).unwrap();
        sink.publish(MonoNs(0), &p);
    }
    sink.advance(MonoNs(100));
    let r = records(&mut sink);
    assert_eq!(r.len(), 8);
    assert_eq!(
        r.iter().map(|r| r.seq).collect::<Vec<_>>(),
        (0..8).collect::<Vec<_>>()
    );
}

#[test]
fn key_refusal_reasons_and_independent_slots() {
    for i in 0..10 {
        let mut sink = key_sink();
        let mut p = plan();
        let reason = match i {
            0 => {
                p.plan_seq = 1;
                RefuseReason::OutOfOrder
            }
            1 => {
                sink.publish(MonoNs(0), &p);
                records(&mut sink);
                p.plan_seq = 1;
                RefuseReason::Unacknowledged
            }
            2 => {
                p.u_ns = MonoNs(301);
                RefuseReason::Window
            }
            3 => {
                p.k_ns = MonoNs(9);
                RefuseReason::Late
            }
            4 => {
                p.authority_gen += 1;
                RefuseReason::Stale
            }
            5 => {
                p.config_gen += 1;
                RefuseReason::Stale
            }
            6 => {
                p.clock = ClockId(9);
                RefuseReason::Stale
            }
            7 => {
                p.epochs.loss += 1;
                RefuseReason::Stale
            }
            8 => {
                p.epochs.mapping += 1;
                RefuseReason::Stale
            }
            _ => {
                sink.stop(MonoNs(0));
                RefuseReason::Stopped
            }
        };
        sink.publish(MonoNs(0), &p);
        assert_eq!(
            kinds(&mut sink),
            vec![KeyRecordKind::Refused(reason)],
            "case {i}"
        );
    }
    let mut sink = key_sink();
    let p = plan();
    sink.publish(MonoNs(0), &p);
    let mut other = p;
    other.slot = Slot::new(1).unwrap();
    sink.publish(MonoNs(0), &other);
    assert_eq!(kinds(&mut sink), vec![KeyRecordKind::Accepted; 2]);
}

#[test]
fn key_refuse_block_drop_and_delay_faults() {
    let p = plan();
    let mut sink = key_sink();
    sink.apply(1, key::Fault::Refuse);
    sink.publish(MonoNs(0), &p);
    assert_eq!(
        kinds(&mut sink),
        vec![KeyRecordKind::Refused(RefuseReason::Refused)]
    );
    assert_eq!(sink.faults_seen(), &[1]);
    let mut sink = key_sink();
    sink.apply(2, key::Fault::Block);
    sink.publish(MonoNs(0), &p);
    assert_eq!(kinds(&mut sink), vec![KeyRecordKind::Pending]);
    sink.advance(MonoNs(90));
    assert!(kinds(&mut sink).is_empty());
    sink.advance(MonoNs(91));
    assert_eq!(
        kinds(&mut sink),
        vec![KeyRecordKind::Refused(RefuseReason::Late)]
    );
    assert_eq!(sink.faults_seen(), &[2]);
    for delayed in [false, true] {
        let mut sink = key_sink();
        sink.publish(MonoNs(0), &p);
        sink.apply(
            3,
            if delayed {
                key::Fault::DelayAck { until: MonoNs(50) }
            } else {
                key::Fault::DropAck
            },
        );
        sink.ack(p.slot, 0).unwrap();
        sink.advance(MonoNs(49));
        let mut next = p;
        next.plan_seq = 1;
        sink.publish(MonoNs(49), &next);
        assert_eq!(
            kinds(&mut sink),
            vec![
                KeyRecordKind::Accepted,
                KeyRecordKind::Refused(RefuseReason::Unacknowledged)
            ]
        );
        sink.advance(MonoNs(50));
        next.plan_seq = 2;
        sink.publish(MonoNs(50), &next);
        assert_eq!(
            kinds(&mut sink),
            vec![if delayed {
                KeyRecordKind::Accepted
            } else {
                KeyRecordKind::Refused(RefuseReason::Unacknowledged)
            }]
        );
        assert_eq!(sink.faults_seen(), &[3]);
    }
}

#[test]
fn reordered_ack_releases_after_next_slot_ack() {
    let mut sink = key_sink();
    let a = plan();
    let mut b = a;
    b.slot = Slot::new(1).unwrap();
    sink.publish(MonoNs(0), &a);
    sink.publish(MonoNs(0), &b);
    sink.apply(7, key::Fault::ReorderAck);
    sink.ack(a.slot, 0).unwrap();
    let mut next = a;
    next.plan_seq = 1;
    sink.publish(MonoNs(1), &next);
    assert_eq!(
        kinds(&mut sink),
        vec![
            KeyRecordKind::Accepted,
            KeyRecordKind::Accepted,
            KeyRecordKind::Refused(RefuseReason::Unacknowledged)
        ]
    );
    sink.ack(b.slot, 0).unwrap();
    next.plan_seq = 2;
    sink.publish(MonoNs(2), &next);
    let mut next_b = b;
    next_b.plan_seq = 1;
    sink.publish(MonoNs(2), &next_b);
    assert_eq!(kinds(&mut sink), vec![KeyRecordKind::Accepted; 2]);
    assert_eq!(sink.faults_seen(), &[7]);
}

#[test]
fn stop_order_at_same_instant_cancels_before_logging() {
    let p = plan();
    let mut sink = key_sink();
    sink.stop(MonoNs(0));
    sink.publish(MonoNs(0), &p);
    sink.advance(p.k_ns);
    assert_eq!(
        kinds(&mut sink),
        vec![KeyRecordKind::Refused(RefuseReason::Stopped)]
    );
    let mut sink = key_sink();
    sink.publish(MonoNs(0), &p);
    sink.stop(MonoNs(0));
    sink.advance(p.k_ns);
    assert_eq!(
        kinds(&mut sink),
        vec![KeyRecordKind::Accepted, KeyRecordKind::Stopped]
    );
}

fn drain_blocks(t: &mut TapeCapture, now: MonoNs) -> (Vec<CaptureBlock>, CapturePoll) {
    let mut out = [0.; 128];
    let mut blocks = Vec::new();
    loop {
        match t.poll(now, &mut out) {
            CapturePoll::Block(b) => blocks.push(b),
            p => return (blocks, p),
        }
    }
}

fn mapped_tape(valid: SampleRange, frames: usize) -> TapeCapture {
    let mut m = map();
    m.valid = valid;
    let b = wav(&vec![1; frames], 1, 48000, 16);
    TapeCapture::open(
        &b,
        sha256(&b),
        clock::FakeClocks::new(m, ClockId(2), MonoNs(0)),
        StreamId(1),
    )
    .unwrap()
}

#[test]
fn a_zero_frame_block_is_refused_not_an_eof() {
    let mut t = tape(&[1; 400]);
    t.push_block(0);
    let mut out = [0.; 128];
    for _ in 0..2 {
        assert_eq!(
            t.poll(MonoNs(i64::MAX), &mut out),
            CapturePoll::Refused(CaptureFault::EmptyBlock)
        );
    }
}

#[test]
fn a_gap_past_the_tape_ends_at_the_last_delivered_sample() {
    for gap in [
        capture::Fault::Overwrite {
            range: range(384, 500),
        },
        capture::Fault::UnknownGap {
            lost: 16,
            uncertainty_samples: 0,
        },
    ] {
        let mut t = tape(&[1; 400]);
        let mut out = [0.; 128];
        for _ in 0..3 {
            assert!(matches!(
                t.poll(MonoNs(i64::MAX), &mut out),
                CapturePoll::Block(_)
            ));
        }
        t.apply(5, &gap);
        for _ in 0..2 {
            assert_eq!(
                t.poll(MonoNs(i64::MAX), &mut out),
                CapturePoll::Eof { final_sample: 384 }
            );
        }
        assert_eq!(t.faults_seen(), [5]);
    }
}

#[test]
fn a_delayed_unmapped_block_publishes_from_its_first_offer() {
    let mut t = mapped_tape(range(0, 100), 400);
    t.apply(
        1,
        &capture::Fault::Delay {
            block_seq: 0,
            ns: 10,
        },
    );
    let mut out = [0.; 128];
    assert_eq!(
        t.poll(MonoNs(0), &mut out),
        CapturePoll::Pending { next: MonoNs(10) }
    );
    assert_eq!(
        t.poll(MonoNs(5), &mut out),
        CapturePoll::Pending { next: MonoNs(10) }
    );
    let CapturePoll::Block(b) = t.poll(MonoNs(10), &mut out) else {
        panic!("the promised instant publishes");
    };
    assert_eq!(
        (b.adc_end_ns, b.stamp_quality),
        (None, StampQuality::Unknown)
    );
    assert_eq!(
        (b.callback_entry_ns, b.delivery_publish_ns),
        (MonoNs(0), MonoNs(10))
    );
    assert_eq!(t.faults_seen(), [1]);
}

#[test]
fn the_last_block_is_stamped_at_the_exclusive_end_of_the_map() {
    let mut t = mapped_tape(range(0, 400), 400);
    let (blocks, end) = drain_blocks(&mut t, MonoNs(i64::MAX));
    assert_eq!(end, CapturePoll::Eof { final_sample: 400 });
    let last = blocks.last().unwrap();
    assert_eq!(last.sample_begin + i64::from(last.frame_count), 400);
    assert_eq!(last.adc_end_ns, Some(map().edge_to_ns(400).unwrap()));
    assert!(
        blocks
            .iter()
            .all(|b| b.stamp_quality == StampQuality::Qualified)
    );
}

#[test]
fn future_stamps_add_up_and_each_is_seen() {
    let mut t = tape(&[1; 400]);
    t.clocks_mut()
        .apply(1, 0, &clock::Fault::FutureStamp { ns: 5 })
        .unwrap();
    t.clocks_mut()
        .apply(2, 0, &clock::Fault::FutureStamp { ns: 7 })
        .unwrap();
    let mut out = [0.; 128];
    let CapturePoll::Block(b) = t.poll(MonoNs(i64::MAX), &mut out) else {
        panic!("block");
    };
    assert_eq!(b.adc_begin_ns, Some(MonoNs(12)));
    assert_eq!(t.clocks().faults_seen(), [1, 2]);
}

#[test]
fn capture_time_overflow_is_refused() {
    let mut t = tape(&[1; 400]);
    t.apply(
        1,
        &capture::Fault::Delay {
            block_seq: 0,
            ns: i64::MAX,
        },
    );
    let mut out = [0.; 128];
    assert_eq!(
        t.poll(MonoNs(0), &mut out),
        CapturePoll::Refused(CaptureFault::Arithmetic(ArithmeticFault::Overflow))
    );
    let mut t = tape(&[1; 400]);
    t.clocks_mut()
        .apply(1, 0, &clock::Fault::FutureStamp { ns: i64::MAX })
        .unwrap();
    let mut out = [0.; 128];
    assert_eq!(
        t.poll(MonoNs(i64::MAX), &mut out),
        CapturePoll::Refused(CaptureFault::Arithmetic(ArithmeticFault::Overflow))
    );
}

#[test]
fn a_refused_suspend_leaves_both_clocks_unchanged() {
    let mut c = clocks();
    let before = *c.map();
    assert_eq!(
        c.apply(1, 0, &clock::Fault::Suspend { host_ns: -1 }),
        Err(ClockError::NegativeSuspend)
    );
    assert_eq!(
        c.apply(2, i64::MAX, &clock::Fault::Suspend { host_ns: 5 }),
        Err(ClockError::Arithmetic(ArithmeticFault::OutsideMap))
    );
    assert_eq!((*c.map(), c.now()), (before, MonoNs(0)));
    assert!(c.faults_seen().is_empty());
}

#[test]
fn the_key_sink_follows_the_mapping_forward() {
    let mut sink = key_sink();
    let mut c = clocks();
    let mut waiting = plan();
    waiting.k_ns = MonoNs(1000);
    sink.publish(MonoNs(0), &waiting);
    c.apply(1, 0, &clock::Fault::EpochChange).unwrap();
    sink.set_map(MonoNs(1), c.map()).unwrap();
    sink.ack(waiting.slot, 0).unwrap();

    let mut stale = plan();
    stale.plan_seq = 1;
    sink.publish(MonoNs(2), &stale);
    let mut current = plan();
    current.plan_seq = 2;
    current.epochs = c.map().epochs;
    sink.publish(MonoNs(2), &current);
    assert_eq!(
        kinds(&mut sink),
        vec![
            KeyRecordKind::Accepted,
            KeyRecordKind::Refused(RefuseReason::Stale),
            KeyRecordKind::Refused(RefuseReason::Stale),
            KeyRecordKind::Accepted,
        ]
    );

    assert_eq!(
        sink.set_map(MonoNs(3), &map()),
        Err(key::MapError::Backward)
    );
    let mut other = *c.map();
    other.clock = ClockId(9);
    assert_eq!(
        sink.set_map(MonoNs(3), &other),
        Err(key::MapError::ClockChanged)
    );
    sink.set_map(MonoNs(3), c.map()).unwrap();
    assert!(kinds(&mut sink).is_empty());
}

#[test]
fn an_unknown_gap_opens_the_loss_epoch_for_both_sinks() {
    let mut t = tape(&[1; 400]);
    let mut out = [0.; 128];
    assert!(matches!(
        t.poll(MonoNs(i64::MAX), &mut out),
        CapturePoll::Block(_)
    ));
    t.apply(
        1,
        &capture::Fault::UnknownGap {
            lost: 5,
            uncertainty_samples: 1,
        },
    );
    let CapturePoll::Block(b) = t.poll(MonoNs(i64::MAX), &mut out) else {
        panic!("block");
    };
    assert_eq!(b.epochs.loss, 1);
    assert_eq!(t.clocks().map().epochs, b.epochs);

    let mut sink = key_sink();
    sink.set_map(MonoNs(0), t.clocks().map()).unwrap();
    let old = plan();
    sink.publish(MonoNs(0), &old);
    let mut current = plan();
    current.plan_seq = 1;
    current.epochs = b.epochs;
    sink.publish(MonoNs(0), &current);
    assert_eq!(
        kinds(&mut sink),
        vec![
            KeyRecordKind::Refused(RefuseReason::Stale),
            KeyRecordKind::Accepted,
        ]
    );

    let mut dac = LogOutputSink::new(map());
    dac.set_map(*t.clocks().map());
    let pcm = [0.5f32; 3];
    assert_eq!(dac.submit(&emission(&pcm, 200)), Err(OutputFault::Stale));
    let mut e = emission(&pcm, 200);
    e.epochs = b.epochs;
    assert_eq!(dac.submit(&e), Ok(()));
}

#[test]
fn a_derived_f32_stream_plays_its_samples_as_they_are() {
    let pcm = [0.25f32, -1.5, f32::MIN_POSITIVE, 3.0e-41, -0.0];
    let bytes: Vec<u8> = pcm.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut t = TapeCapture::open_f32(&bytes, sha256(&bytes), clocks(), StreamId(4)).unwrap();
    t.push_block(3);
    let mut out = [0.; 128];
    let mut got = Vec::new();
    loop {
        match t.poll(MonoNs(i64::MAX), &mut out) {
            CapturePoll::Block(b) => {
                assert_eq!(
                    (b.format, b.source_channels, b.channel),
                    (SampleFormat::F32, 1, 0)
                );
                assert_eq!(b.sample_begin, got.len() as i64);
                got.extend_from_slice(&out[..b.frame_count as usize]);
            }
            CapturePoll::Eof { final_sample } => {
                assert_eq!(final_sample, 5);
                break;
            }
            p => panic!("{p:?}"),
        }
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got), bits(&pcm));
    let mut t = TapeCapture::open_f32(&bytes, Digest([0; 32]), clocks(), StreamId(4)).unwrap();
    assert_eq!(
        t.poll(MonoNs(i64::MAX), &mut out),
        CapturePoll::Refused(CaptureFault::TapeMismatch)
    );
    assert!(matches!(
        TapeCapture::open_f32(&bytes[1..], sha256(&bytes[1..]), clocks(), StreamId(4)),
        Err(WavError::Truncated)
    ));
}
