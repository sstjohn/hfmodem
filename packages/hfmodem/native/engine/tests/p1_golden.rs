// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! P1 kernel references at Hann residues, tone rebase edges, push partitions
//! and padded reads. Discrete outputs stay exact; floats use one portable
//! fingerprint. Regenerate with `cargo run -p hfmodem-engine --example
//! generate_float_references -- --overwrite` on macOS, never by running a test.

#[path = "../test-support/fingerprint.rs"]
mod fingerprint;
use fingerprint::Fingerprint;

use hfmodem_engine::receive::coordinates::Frequency;
use hfmodem_engine::receive::p1_hann::HannBank;
use hfmodem_engine::receive::p1_memory::Memory;
use hfmodem_engine::receive::p1_tones::{Arithmetic, Readout, ToneBank};
use hfmodem_engine::receive::{
    p1_call_scan, p1_connect, p1_control, p1_decision, p1_grid, p1_memory, p1_packet, p1_profile,
    p1_rolling,
};

/// FNV-1a for discrete outputs only, alongside tolerant numeric evidence.
struct Record {
    exact: u64,
    numeric: Fingerprint,
}
impl Record {
    fn new() -> Self {
        Self {
            exact: 0xcbf29ce484222325,
            numeric: Fingerprint::new(),
        }
    }
    fn u(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.exact = (self.exact ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    fn f(&mut self, v: f32) {
        self.d(f64::from(v));
    }
    fn d(&mut self, v: f64) {
        self.numeric.push(v);
    }
    fn s(&mut self, s: &str) {
        s.bytes().for_each(|b| self.u(u64::from(b)));
        self.u(u64::MAX);
    }
    fn line(&self, name: &str) -> String {
        format!("{name} {:016x} {}", self.exact, self.numeric.line())
    }
}

// Evaluate the fixture's existing f32 phase in f64 before rounding the sine to
// f32: platform sinf errors of one f32 ulp must not change the fixture input.
fn fixture_sine(phase: f32) -> f32 {
    f64::from(phase).sin() as f32
}

/// FSK at 1400/1600 Hz from the seed's bits, with noise, and CS1 at `cs`.
fn tape(n: usize, seed: u32, cs: usize) -> Vec<f32> {
    let (mut s, mut bits) = (seed, seed.wrapping_mul(2654435761));
    let mut x: Vec<f32> = (0..n)
        .map(|i| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (s >> 8) as f32 / 8388608.0 - 1.0;
            if i % 480 == 0 {
                bits = bits.wrapping_mul(1103515245).wrapping_add(12345);
            }
            let f = if (bits >> 16) & 1 == 1 {
                1400.0
            } else {
                1600.0
            };
            0.8 * fixture_sine(std::f32::consts::TAU * f * i as f32 / 48000.0) + 0.3 * noise
        })
        .collect();
    for bit in 0..12 {
        let f = if (0x4d5 >> bit) & 1 == 1 {
            1400.0
        } else {
            1600.0
        };
        for i in cs + bit * 480..cs + (bit + 1) * 480 {
            x[i] = 0.1 * x[i] + fixture_sine(std::f32::consts::TAU * f * i as f32 / 48000.0);
        }
    }
    x
}

fn arithmetics() -> Vec<Arithmetic> {
    [Arithmetic::Scalar, Arithmetic::Neon]
        .into_iter()
        .filter(|a| Arithmetic::from_id(a.id()).is_ok())
        .collect()
}

fn pair() -> [Frequency; 2] {
    p1_connect::fixed_pair()
}

pub fn references() -> String {
    let mut out = Vec::new();
    let mut put = |name: String, h: Record| out.push(h.line(&name));
    for seed in [7101, 18001, 18002, 18003] {
        let x = tape(200_000, seed, 100_000);
        for a in arithmetics() {
            let t = &x[90_000..150_000];
            for start in [0i64, 13, 4090, -5003] {
                let mut h = Record::new();
                for part in [1usize, 4097, t.len()] {
                    let mut bank = ToneBank::with_arithmetic(start, t.len(), pair(), a).unwrap();
                    for (i, c) in t.chunks(part).enumerate() {
                        bank.push(start + (i * part) as i64, c).unwrap();
                    }
                    for sps in [240, 480] {
                        for (lo, len, pad) in [
                            (0, 60_000, false),
                            (4000, 30_001, false),
                            (-100, 3000, true),
                        ] {
                            for r in [Readout::All, Readout::Magnitudes, Readout::Powers] {
                                let s = bank.read_variant(start + lo, len, sps, pad, r).unwrap();
                                s.sums.iter().flatten().flatten().for_each(|v| h.f(*v));
                                s.magnitudes.iter().flatten().for_each(|v| h.f(*v));
                                s.powers.iter().flatten().for_each(|v| h.f(*v));
                            }
                        }
                    }
                }
                put(format!("tones/{seed}/{a:?}/{start}"), h);
            }
            let au = &x[95_000..110_000];
            let cfg = p1_grid::Config {
                baud: 100,
                duration: 0.12,
                frequencies: pair(),
                threshold: 0.0,
                msb_first: false,
                stop_first: false,
            };
            let mut h = Record::new();
            match p1_grid::read(au, &[0.01, 0.05, 0.104, 0.11], &cfg, a) {
                Ok(g) => {
                    h.u(g.selected.map_or(u64::MAX, |s| s as u64));
                    for t in &g.trials {
                        h.d(t.position);
                        t.scores.iter().for_each(|v| h.d(*v));
                        h.u(t.winner.map_or(u64::MAX, |w| w as u64));
                        t.bit_margins.iter().flatten().for_each(|v| h.d(*v));
                        if let Some((i, e, s)) = t.cs {
                            [i as u64, e as u64, s as u64]
                                .into_iter()
                                .for_each(|v| h.u(v));
                        }
                        h.d(t.excess.unwrap_or(-1.0));
                        h.s(t.reason);
                    }
                }
                Err(e) => h.s(e),
            }
            put(format!("grid/{seed}/{a:?}"), h);
            let reads: &[_] = if seed == 7101 {
                &[(90_000, 130_000, None), (60_000, 180_000, Some("W9SSJ"))]
            } else {
                &[(90_000, 130_000, None)]
            };
            for &(lo, hi, call) in reads {
                let mut h = Record::new();
                let (robust, normal) = match call {
                    Some(c) => p1_call_scan::call_images(c).unwrap(),
                    None => (Vec::new(), Vec::new()),
                };
                let mut s = p1_rolling::RxP1Rolling::new(
                    &x[lo..hi],
                    a.id(),
                    0.5,
                    true,
                    true,
                    false,
                    call.map(str::to_owned),
                    false,
                    4096,
                )
                .unwrap();
                s.live_config(2, 0.00125, 0.139);
                match s.complete(&robust, &normal) {
                    Ok(()) => {
                        for o in s.record().observations {
                            match o {
                                p1_rolling::Observation::Control(t, c, acq) => {
                                    h.d(*t);
                                    h.s(&format!("C {c:?} {acq}"));
                                }
                                p1_rolling::Observation::Connect(t, c, k) => {
                                    h.d(*t);
                                    h.d(c.3);
                                    h.s(&format!("N {} {} {} {} {k}", c.0, c.1, c.2, c.4));
                                }
                                p1_rolling::Observation::Packet(st, p) => h.s(&format!(
                                    "P {st} {:?} {} {} {} {} {}",
                                    p.payload, p.status, p.header, p.baud, p.invert, p.breakin
                                )),
                                p1_rolling::Observation::Presence(t, r) => {
                                    h.d(*t);
                                    h.s(if r.is_some() { "R some" } else { "R none" });
                                    for v in r.into_iter().flatten() {
                                        h.d(*v);
                                    }
                                }
                            }
                        }
                        h.u(s.record().requests.len() as u64);
                    }
                    Err(e) => h.s(e),
                }
                put(format!("rolling/{seed}/{a:?}/{lo}"), h);
            }
            let au = &x[99_000..160_000];
            let mut h = Record::new();
            match p1_packet::expected(au, a) {
                Ok(p) => h.s(&format!(
                    "{:?}",
                    p.map(|p| (p.payload, p.status, p.header, p.baud, p.invert, p.start))
                )),
                Err(e) => h.s(e),
            }
            for p in p1_packet::rolling(au, a, 128).unwrap_or_default() {
                h.s(&format!("{:?} {} {}", p.payload, p.status, p.start));
            }
            put(format!("packet/{seed}/{a:?}"), h);
            let mut h = Record::new();
            for t in p1_profile::reply_tones(au, a).unwrap() {
                t.into_iter().for_each(|v| h.d(v));
            }
            if let Some(r) = p1_profile::reply(au, a).unwrap() {
                r.into_iter().for_each(|v| h.d(v));
            }
            put(format!("reply/{seed}/{a:?}"), h);
            let mut h = Record::new();
            for (t0, mode) in [(0.1, "session"), (0.35, "anchored"), (0.6, "recovery")] {
                match p1_control::read(&x[90_000..330_000.min(x.len())], t0, mode, a) {
                    Ok(c) => h.s(&format!("{:?} {:?} {}", c.cs, c.source, c.passes.len())),
                    Err(e) => h.s(e),
                }
            }
            put(format!("control/{seed}/{a:?}"), h);
            let mut h = Record::new();
            for baud in [100, 200] {
                let s = p1_memory::packet_softs(au, baud, a).unwrap();
                s.values.iter().chain(&s.scores).for_each(|v| h.d(*v));
                h.u(s.best.map_or(u64::MAX, |b| b as u64));
            }
            let mut memory = Memory::default();
            for i in 0..3 {
                let p =
                    p1_decision::expected(&memory, &x[i * 40_000..i * 40_000 + 60_000], a).unwrap();
                for l in &p.state.lanes {
                    l.copies
                        .iter()
                        .for_each(|c| c.values.iter().for_each(|v| h.d(*v)));
                }
                memory = p.state;
            }
            put(format!("memory/{seed}/{a:?}"), h);
        }
        let mut h = Record::new();
        for start in [0i64, 17, -48 * 7 - 5] {
            for part in [1000usize, 200_000] {
                let mut bank = HannBank::new(start, x.len(), 3).unwrap();
                for (i, c) in x.chunks(part).enumerate() {
                    bank.push(start + (i * part) as i64, c).unwrap();
                }
                for (lo, len, pad) in [
                    (7, 40_000, false),
                    (100_000, 50_000, false),
                    (-500, 20_000, true),
                ] {
                    let p = bank.profile(start + lo, len, pad).unwrap();
                    for v in p.p1.iter().chain(&p.wide).chain(&p.centres) {
                        h.d(*v);
                    }
                    p.magnitudes.iter().flatten().for_each(|v| h.d(*v));
                }
            }
        }
        put(format!("hann/{seed}"), h);
    }
    out.join("\n") + "\n"
}

#[test]
fn p1_kernels_match_their_recorded_digests() {
    let actual = references();
    let expected = include_str!("p1_golden.txt");
    let has_neon = arithmetics().contains(&Arithmetic::Neon);
    let expected_names: Vec<_> = expected
        .lines()
        .map(|line| line.split_whitespace().next().unwrap())
        .filter(|name| has_neon || !name.split('/').any(|part| part == "Neon"))
        .collect();
    let actual_names: Vec<_> = actual
        .lines()
        .map(|line| line.split_whitespace().next().unwrap())
        .collect();
    assert_eq!(
        actual_names, expected_names,
        "complete supported reference inventory"
    );
    // x86 has no NEON implementation; every supported arithmetic uses the same
    // platform-independent reference row, without requiring unavailable kernels.
    for line in actual.lines() {
        let name = line.split_whitespace().next().unwrap();
        let reference = expected
            .lines()
            .find(|r| r.split_whitespace().next() == Some(name))
            .unwrap_or_else(|| panic!("missing portable reference {name}"));
        let a: Vec<_> = line.split_whitespace().collect();
        let b: Vec<_> = reference.split_whitespace().collect();
        assert_eq!(&a[..3], &b[..3], "{name}: discrete outputs and float count");
        Fingerprint::check_lines(&a[2..].join(" "), &b[2..].join(" "));
    }
}

#[test]
fn p1_fingerprint_rejects_a_changed_sample_block() {
    let mut x = tape(60_000, 7101, 30_000);
    let fingerprint = |x: &[f32]| {
        let mut bank = ToneBank::with_arithmetic(0, x.len(), pair(), Arithmetic::Scalar).unwrap();
        bank.push(0, x).unwrap();
        let s = bank
            .read_variant(0, x.len(), 480, false, Readout::All)
            .unwrap();
        let mut f = Fingerprint::new();
        s.sums
            .iter()
            .flatten()
            .flatten()
            .for_each(|v| f.push(f64::from(*v)));
        f
    };
    let reference = fingerprint(&x);
    for v in &mut x[30_000..30_048] {
        *v *= 1.001;
    }
    assert!(!fingerprint(&x).matches(&reference));
}
