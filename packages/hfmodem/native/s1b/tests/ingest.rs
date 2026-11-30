// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Ingest runs between a read's steps on the worker's thread, so it must
//! leave that thread's FFT plans as the last read left them: plan eviction
//! follows transform order, and the bootstrap measured reads with no other
//! transform between them.
use std::{path::Path, thread};

use hfmodem_engine::{
    boundary::*,
    p1::{Arithmetic, Config, P1Rx, Tones},
    receive::spectral::FftCache,
};
use hfmodem_s1::{
    compare,
    outputs::{Bounded, Digester},
};

fn block(seq: u64, begin: i64) -> CaptureBlock {
    CaptureBlock {
        block_seq: seq,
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
    }
}

#[test]
fn ingest_does_no_fft_work() {
    thread::spawn(|| {
        let registry =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../s1/tests/fixtures/comparators.json");
        let bounded = Bounded::from_registry(&compare::load_registry(registry).unwrap()).unwrap();
        let mut rx = P1Rx::new(
            Config {
                history_samples: 1 << 18,
                hann_cache_blocks: 64,
                slots: 64,
                arithmetic: Arithmetic::Scalar,
                tones: Tones::Stream,
                start: 0,
                connect_gen: 0,
                rebuild: false,
                trials: false,
                unit_policy: None,
            },
            Digester::new(bounded),
        )
        .unwrap();
        let mut fft = FftCache;
        fft.spectrum(&[1.0; 300], 512).unwrap();
        let before = (fft.planned_sizes(), fft.cache_hits(), fft.storage_stats());
        let pcm: Vec<f32> = (0..128)
            .map(|i| ((i * 37) % 101) as f32 / 101.0 - 0.5)
            .collect();
        for seq in 0..400u64 {
            rx.ingest(&block(seq, seq as i64 * 128), &pcm).unwrap();
        }
        assert_eq!(rx.counters().samples_ingested, 400 * 128);
        assert_eq!(
            (fft.planned_sizes(), fft.cache_hits(), fft.storage_stats()),
            before
        );
    })
    .join()
    .unwrap();
}
