// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
#![allow(dead_code)]
use hfmodem_engine::boundary::*;
use hfmodem_s1::{
    digest::{sha256, waveform_id},
    fake::{capture::TapeCapture, clock::FakeClocks},
};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

pub struct Temp(pub PathBuf);
impl Temp {
    pub fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "hfmodem-s1-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

pub fn range(b: i64, e: i64) -> SampleRange {
    SampleRange::new(b, e).unwrap()
}

pub fn map() -> SampleMap {
    SampleMap {
        clock: ClockId(1),
        epochs: Epochs::default(),
        origin_sample: 0,
        origin_ns: MonoNs(0),
        rate: Rational::integer(48000),
        rate_interval: range(-1_000_000, 1_000_000),
        uncertainty_ns: 0,
        quality: StampQuality::Qualified,
        valid: range(-1_000_000, 1_000_000),
        calibration_id: 0,
    }
}

pub fn clocks() -> FakeClocks {
    FakeClocks::new(map(), ClockId(2), MonoNs(0))
}

pub fn wav(samples: &[i16], channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let mut data = Vec::new();
    for &x in samples {
        data.extend_from_slice(&x.to_le_bytes());
        for _ in 1..channels {
            data.extend_from_slice(&x.wrapping_add(12345).to_le_bytes());
        }
    }
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    b.extend_from_slice(&(channels * 2).to_le_bytes());
    b.extend_from_slice(&bits.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(data.len() as u32).to_le_bytes());
    b.extend(data);
    b
}

pub fn tape(samples: &[i16]) -> TapeCapture {
    let b = wav(samples, 2, 48000, 16);
    TapeCapture::open(&b, sha256(&b), clocks(), StreamId(3)).unwrap()
}

pub fn opportunity() -> OpportunityId {
    OpportunityId {
        session_id: u128::MAX,
        grid_epoch: 3,
        raster_index: -2,
        subslot: 1,
        direction: 0,
    }
}

pub fn plans() -> (PlanRow, (OpportunityId, u32, Capsule), Vec<f32>) {
    let pcm = vec![0.5, -0.25, 0.0];
    let w = waveform_id(&pcm);
    let o = opportunity();
    (
        PlanRow {
            plan_id: 7,
            opportunity_id: o,
            path_id: 2,
            predicate: 4,
            required_request: RequestId::new(1, 2),
            required_decision: sha256(b"decision"),
            waveform: w,
            frames: 3,
            transition_id: 9,
            credit_delta: -1,
            next_default: 8,
        },
        (
            o,
            2,
            Capsule {
                capsule_id: 8,
                waveform: w,
                frames: 3,
                max_key_samples: 4,
            },
        ),
        pcm,
    )
}
