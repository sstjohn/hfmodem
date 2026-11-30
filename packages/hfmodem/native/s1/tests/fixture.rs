// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
mod common;
use common::*;
use hfmodem_engine::boundary::*;
use hfmodem_s1::{
    digest::{sha256, to_hex},
    fake::{Fault, capture, clock, key, output},
    fixture::*,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::PathBuf};

fn script() -> Vec<ScriptLine> {
    let mut ops = vec![
        Op::Block { frames: 128 },
        Op::Commit(RequestId::new(1, 2)),
        Op::Cancel(RequestId::new(1, 3)),
        Op::ClearMemory,
        Op::Reset {
            connect_gen: 1,
            start: -1,
        },
        Op::UOp {
            name: "outside".into(),
            support: range(-1, 4),
        },
        Op::HostNs(MonoNs(3)),
        Op::Eof { final_sample: 400 },
    ];
    let variants = vec![
        RxParams::Rolling {
            acquiring: true,
            linked: false,
            mycall: b"W9SSJ".iter().copied().collect(),
            strict: true,
            cs_max_errors: 3,
        },
        RxParams::Packet,
        RxParams::Profile,
        RxParams::Control { at_s: -0.0 },
        RxParams::Timing {
            at_s: f64::from_bits(0x7ff8000000001234),
        },
        RxParams::Grid {
            since_tx: -7,
            positions_s: [f64::from_bits(1), f64::INFINITY, f64::NEG_INFINITY]
                .into_iter()
                .collect(),
            threshold: 1.0,
        },
        RxParams::Acquire {
            at_s: f64::MAX,
            duration_s: f64::MIN,
            span_s: f64::MIN_POSITIVE,
        },
    ];
    for params in variants {
        ops.push(Op::Request(RxRequest {
            id: RequestId::new(1, 2),
            support: range(-2, 8),
            valid: range(0, 7),
            release_sample: 9,
            cutoff_sample: 10,
            common: Common {
                duration_s: 1.0,
                acquire_hop_s: -0.0,
                acquire_span_s: f64::from_bits(1),
                frequencies: [Rational::new(-3, 2).unwrap(), Rational::integer(1600)],
            },
            params,
        }));
    }
    let faults = vec![
        Fault::Clock(clock::Fault::Drift {
            ppm: Rational::new(1, 3).unwrap(),
        }),
        Fault::Clock(clock::Fault::FutureStamp { ns: -2 }),
        Fault::Clock(clock::Fault::Uncertainty { ns: 3 }),
        Fault::Clock(clock::Fault::EpochChange),
        Fault::Clock(clock::Fault::Suspend { host_ns: 4 }),
        Fault::Capture(capture::Fault::Blocks {
            frames: vec![1, 128, u32::MAX],
        }),
        Fault::Capture(capture::Fault::Delay {
            block_seq: u64::MAX,
            ns: 5,
        }),
        Fault::Capture(capture::Fault::Overwrite { range: range(1, 3) }),
        Fault::Capture(capture::Fault::UnknownGap {
            lost: 3,
            uncertainty_samples: u64::MAX,
        }),
        Fault::Capture(capture::Fault::Eof { final_sample: 4 }),
        Fault::Output(output::Fault::Underrun { at: -1 }),
        Fault::Output(output::Fault::ShortWrite { frames: 2 }),
        Fault::Output(output::Fault::MappingLoss),
        Fault::Output(output::Fault::Latency { ns: 3 }),
        Fault::Output(output::Fault::EndpointDeath),
        Fault::Key(key::Fault::DropAck),
        Fault::Key(key::Fault::DelayAck { until: MonoNs(9) }),
        Fault::Key(key::Fault::ReorderAck),
        Fault::Key(key::Fault::Refuse),
        Fault::Key(key::Fault::Block),
    ];
    for (i, fault) in faults.into_iter().enumerate() {
        ops.push(Op::Fault {
            fault_id: i as u32,
            fault,
        });
    }
    ops.into_iter()
        .enumerate()
        .map(|(i, op)| ScriptLine {
            seq: i as u64,
            at_sample: i as i64,
            op,
        })
        .collect()
}

/// A version-1 negative fixture: it may carry plans and a ledger, which
/// version 1 reads without the S1b checks (tests/s1b.rs has those).
fn body() -> Value {
    let digest = to_hex(&sha256(b"reference"));
    json!({
        "schema_version": 1,
        "kind": "negative",
        "data": [],
        "capture": {"stream": "tape.wav"},
        "comparators": {"digest": to_hex(&sha256(b"{}"))},
        "session_id": format!("{:032x}", u128::MAX),
        "config_gen": 1,
        "authority_gen": 2,
        "grid_epoch": 3,
        "limits": {"history_samples": 4096, "tone_history_samples": 4096, "hann_cache_blocks": 4},
        "horizon_sample": 1_000_000,
        "reference": {
            "source_revision": "frozen",
            "normalized_ast_digest": digest,
            "rx_fingerprint": "rx-1",
            "argv": ["--answer", "KE5YTA"],
            "forced_python_paths": ["fold_grid"],
        },
        "generator": {"path": "perf/s1_fixtures.py", "revision": "frozen", "digest": digest},
        "arithmetic_id": "p1-f32-scalar-h64-stream-v1",
        "clock_profile": {"calibration_id": 0},
        "initial_state": {},
        "r5_join": {"occurrences": 0},
        "r5_exact": true,
        "labels": ["noise"],
        "unresolved": [],
    })
}

/// Every provenance key the reader requires; dropping any one is refused.
const REQUIRED_FACTS: [&str; 9] = [
    "reference",
    "generator",
    "arithmetic_id",
    "clock_profile",
    "initial_state",
    "r5_join",
    "r5_exact",
    "labels",
    "unresolved",
];

fn files(script: &[ScriptLine]) -> Vec<(&'static str, Vec<u8>)> {
    let (r, c, _) = plans();
    vec![
        ("script.jsonl", encode_script(script).unwrap()),
        (
            "events.jsonl",
            b"{\"at_sample\":0,\"event\":1}\n{\"at_sample\":500000,\"event\":2}\n".to_vec(),
        ),
        (
            "witness.jsonl",
            b"{\"bits\":\"3ff0000000000000\"}\n".to_vec(),
        ),
        ("final.json", b"{}".to_vec()),
        ("plans.jsonl", encode_plans(&[r], &[c]).unwrap()),
        ("ledger.jsonl", b"{\"reason\":\"non-keying\"}\n".to_vec()),
    ]
}

struct Setup {
    temp: Temp,
    dir: PathBuf,
    data: PathBuf,
    body: Value,
    files: Vec<(&'static str, Vec<u8>)>,
    id: Digest,
}

fn setup(s: &[ScriptLine]) -> Setup {
    let temp = Temp::new();
    let data = temp.0.join("data");
    fs::create_dir(&data).unwrap();
    fs::write(temp.0.join("comparators.json"), b"{}").unwrap();
    let mut b = body();
    let (_, _, pcm) = plans();
    let wave = pcm.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let wave_name = format!("{}.f32", to_hex(&sha256(&wave)));
    let tape = wav(&[-32768, 0, 32767], 2, 48000, 16);
    b["data"] = json!([{"name":"tape.wav","digest":to_hex(&sha256(&tape)),"bytes":tape.len(),"frames":3,"rate":48000,"channels":2,"format":"i16"},{"name":wave_name,"digest":to_hex(&sha256(&wave)),"bytes":wave.len(),"frames":3,"rate":48000,"channels":1,"format":"f32"}]);
    fs::write(data.join("tape.wav"), tape).unwrap();
    fs::write(data.join(wave_name), wave).unwrap();
    let files = files(s);
    let (dir, id) = write(&temp.0, b.clone(), &files).unwrap();
    Setup {
        temp,
        dir,
        data,
        body: b,
        files,
        id,
    }
}

fn directory(p: &std::path::Path) -> BTreeMap<String, Vec<u8>> {
    fs::read_dir(p)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            (
                e.file_name().into_string().unwrap(),
                fs::read(e.path()).unwrap(),
            )
        })
        .collect()
}

#[test]
fn full_fixture_round_trip_and_deterministic_write() {
    let s = script();
    let f = setup(&s);
    let opened = open(&f.dir, &f.data).unwrap();
    assert_eq!(
        encode_script(&opened.script).unwrap(),
        encode_script(&s).unwrap()
    );
    let (r, c, _) = plans();
    assert_eq!(opened.plans, Some((vec![r], vec![c])));
    assert_eq!(
        opened.files,
        f.files
            .iter()
            .cloned()
            .map(|(n, b)| (n.into(), b))
            .collect()
    );
    assert_eq!(
        opened.id,
        sha256(&fs::read(f.dir.join("manifest.json")).unwrap())
    );
    assert_eq!(f.dir.file_name().unwrap(), to_hex(&f.id).as_str());
    for entry in &opened.manifest.files {
        let b = &opened.files[&entry.name];
        assert_eq!(entry.digest, sha256(b));
        assert_eq!(entry.bytes, b.len() as u64);
    }
    for entry in &opened.manifest.data {
        let b = fs::read(f.data.join(&entry.name)).unwrap();
        assert_eq!(entry.digest, sha256(&b));
        assert_eq!(entry.bytes, b.len() as u64);
    }
    let before = directory(&f.dir);
    let (again, id) = write(&f.temp.0, f.body, &f.files).unwrap();
    assert_eq!(again, f.dir);
    assert_eq!(id, f.id);
    assert_eq!(before, directory(&again));
    assert_eq!(opened.manifest.raw["reference"], body()["reference"]);
}

#[test]
fn perturbed_copies_are_refused() {
    for case in 0..8 {
        let f = setup(&script());
        let copy = f.temp.0.join("copy");
        fs::create_dir(&copy).unwrap();
        fs::write(copy.join("comparators.json"), b"{}").unwrap();
        let dir = copy.join(to_hex(&f.id));
        fs::create_dir(&dir).unwrap();
        for (n, b) in directory(&f.dir) {
            fs::write(dir.join(n), b).unwrap();
        }
        let expected = match case {
            0 => {
                let mut v: Value =
                    serde_json::from_slice(&fs::read(dir.join("manifest.json")).unwrap()).unwrap();
                let d = v["files"][0]["digest"].as_str().unwrap();
                let mut b = d.as_bytes().to_vec();
                b[0] = if b[0] == b'0' { b'1' } else { b'0' };
                v["files"][0]["digest"] = json!(String::from_utf8(b).unwrap());
                fs::write(dir.join("manifest.json"), canonical(&v).unwrap()).unwrap();
                FixtureError::IdMismatch
            }
            1 => {
                fs::write(
                    dir.join("events.jsonl"),
                    b"{\"at_sample\":0,\"event\":0}\n{\"at_sample\":500000,\"event\":2}\n",
                )
                .unwrap();
                FixtureError::DigestMismatch {
                    name: "events.jsonl".into(),
                }
            }
            2 => {
                fs::write(dir.join("events.jsonl"), b"{\"event\":1}\n").unwrap();
                FixtureError::LengthMismatch {
                    name: "events.jsonl".into(),
                }
            }
            3 => {
                let mut s = script();
                if let Op::Request(r) = &mut s[8].op {
                    r.support = range(-1, 8);
                }
                fs::write(dir.join("script.jsonl"), encode_script(&s).unwrap()).unwrap();
                FixtureError::DigestMismatch {
                    name: "script.jsonl".into(),
                }
            }
            4 => {
                let p = f.data.join("tape.wav");
                let mut b = fs::read(&p).unwrap();
                b[44] ^= 1;
                fs::write(p, b).unwrap();
                FixtureError::DigestMismatch {
                    name: "tape.wav".into(),
                }
            }
            5 => {
                fs::write(dir.join("extra"), b"extra").unwrap();
                FixtureError::Unlisted("extra".into())
            }
            6 => {
                fs::write(copy.join("comparators.json"), b"[]").unwrap();
                FixtureError::DigestMismatch {
                    name: "comparators.json".into(),
                }
            }
            _ => {
                let p = &f.body["data"][1]["name"].as_str().unwrap();
                let path = f.data.join(p);
                let mut b = fs::read(&path).unwrap();
                b[0] ^= 1;
                fs::write(path, b).unwrap();
                FixtureError::DigestMismatch { name: (*p).into() }
            }
        };
        assert_eq!(open(&dir, &f.data).unwrap_err(), expected, "case {case}");
    }
}

#[test]
fn a_deterministic_rewrite_is_not_a_certificate() {
    for duplicate in [false, true] {
        let mut s = script();
        if duplicate {
            let n = s.len();
            s[n - 1].op = s[n - 2].op.clone();
        } else {
            s[1].seq = 2;
        }
        let f = setup(&s);
        let before = directory(&f.dir);
        let (dir, id) = write(&f.temp.0, f.body, &f.files).unwrap();
        assert_eq!(id, f.id);
        assert_eq!(before, directory(&dir));
        for dir in [&dir, &f.dir] {
            let err = open(dir, &f.data).unwrap_err();
            if duplicate {
                assert!(matches!(err, FixtureError::DuplicateFault(_)));
            } else {
                assert!(matches!(err, FixtureError::Seq(_)));
            }
        }
    }
}

fn mutate_line(mutator: impl FnOnce(&mut Value)) -> FixtureError {
    let b = encode_script(&script()).unwrap();
    let mut v: Value = serde_json::from_slice(b.split(|&c| c == b'\n').nth(8).unwrap()).unwrap();
    v["seq"] = json!(0);
    mutator(&mut v);
    let mut b = canonical(&v).unwrap().into_bytes();
    b.push(b'\n');
    decode_script(&b).unwrap_err()
}

#[test]
fn script_validation_and_canonical_spelling() {
    for n in [0, 3, 1] {
        let mut s = script();
        s[2].seq = n;
        assert!(matches!(
            decode_script(&encode_script(&s).unwrap()),
            Err(FixtureError::Seq(_))
        ));
    }
    let mut s = script();
    s[1].at_sample = -1;
    assert_eq!(
        decode_script(&encode_script(&s).unwrap()).unwrap_err(),
        FixtureError::Order { seq: 1 }
    );
    for b in [
        b"{ \"at_sample\":0,\"op\":{\"clear_memory\":{}},\"seq\":0}\n".as_slice(),
        b"{\"at_sample\":0,\"op\":{\"clear_memory\":{}},\"seq\":0}",
        b"\n",
        b"{}\n\n",
    ] {
        assert!(matches!(
            decode_script(b),
            Err(FixtureError::NotCanonical { .. })
        ));
    }
    assert_eq!(
        decode_script(b"{\"at_sample\":0.0,\"op\":{\"clear_memory\":{}},\"seq\":0}\n").unwrap_err(),
        FixtureError::Float
    );
    assert!(matches!(decode_script(b"{\"at_sample\":0,\"op\":{\"fault\":{\"fault\":{\"drop_ack\":{}},\"fault_id\":0,\"target\":\"output\"}},\"seq\":0}\n"),Err(FixtureError::Malformed { .. })));
    assert!(matches!(
        mutate_line(|v| v["op"]["request"]["common"]["frequencies"][0] = json!([2, 2])),
        FixtureError::Malformed { .. }
    ));
    assert_eq!(
        mutate_line(|v| v["op"]["request"]["params"]["rolling"]["mycall"] = json!("A".repeat(17))),
        FixtureError::Capacity
    );
    assert_eq!(
        mutate_line(
            |v| v["op"]["request"]["params"] = json!({"grid":{"since_tx":0,"positions_s":vec!["0000000000000000";65],"threshold":"0000000000000000"}})
        ),
        FixtureError::Capacity
    );
    for bad in ["ABCDEF0123456789", "0", "gggggggggggggggg"] {
        assert!(matches!(
            mutate_line(|v| v["op"]["request"]["common"]["duration_s"] = json!(bad)),
            FixtureError::Malformed { .. }
        ));
    }
    assert!(matches!(
        mutate_line(|v| v["op"]["request"]["id"]["connect_gen"] = json!(u64::MAX)),
        FixtureError::Malformed { .. }
    ));
    assert!(matches!(
        mutate_line(|v| v["op"]["request"]["params"]["rolling"]["mycall"] = json!("é")),
        FixtureError::Malformed { .. }
    ));
    assert_eq!(
        canonical(&json!({"nested":[{"float":1.0}]})),
        Err(FixtureError::Float)
    );
}

#[test]
fn random_float_bits_and_plan_widths_round_trip() {
    let mut rng = Rng(0x1234);
    for _ in 0..512 {
        let x = f64::from_bits(rng.next());
        let mut s = script();
        if let Op::Request(r) = &mut s[8].op {
            r.common.duration_s = x;
            r.common.acquire_hop_s = f64::from_bits(rng.next());
            r.params = RxParams::Acquire {
                at_s: x,
                duration_s: f64::from_bits(rng.next()),
                span_s: f64::from_bits(rng.next()),
            };
        }
        let b = encode_script(&s).unwrap();
        assert_eq!(encode_script(&decode_script(&b).unwrap()).unwrap(), b);
        let (mut r, mut c, _) = plans();
        r.plan_id = rng.next();
        r.credit_delta = rng.next() as i32;
        r.opportunity_id.session_id = (u128::from(rng.next()) << 64) | u128::from(rng.next());
        r.opportunity_id.raster_index = rng.next() as i64;
        r.opportunity_id.direction = rng.next() as u8;
        c.0 = r.opportunity_id;
        c.2.capsule_id = rng.next();
        let b = encode_plans(&[r], &[c]).unwrap();
        assert_eq!(decode_plans(&b).unwrap(), (vec![r], vec![c]));
    }
}

#[test]
fn writer_refuses_structural_defects_before_writing() {
    let temp = Temp::new();
    for name in ["", ".", "../x", "a/b", "a\\b", "manifest.json", "a..b"] {
        let mut f = files(&script());
        f.push((name, b"{}".to_vec()));
        assert!(matches!(
            write(&temp.0, body(), &f),
            Err(FixtureError::Malformed { .. })
        ));
    }
    let mut f = files(&script());
    f.push(("final.json", b"{}".to_vec()));
    assert!(matches!(
        write(&temp.0, body(), &f),
        Err(FixtureError::Malformed { .. })
    ));
    let mut f = files(&script());
    f[1].1 = b"{ \"event\":1}\n".to_vec();
    assert!(matches!(
        write(&temp.0, body(), &f),
        Err(FixtureError::NotCanonical { .. })
    ));
    for change in [
        json!({"schema_version":3}),
        json!({"session_id":"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF"}),
        json!({"kind":"unknown"}),
        json!({"config_gen":-1}),
    ] {
        let mut b = body();
        for (k, v) in change.as_object().unwrap() {
            b[k] = v.clone();
        }
        assert!(matches!(
            write(&temp.0, b, &files(&script())),
            Err(FixtureError::Malformed { .. })
        ));
    }
    let mut b = body();
    b["untyped"] = json!(0.5);
    assert_eq!(
        write(&temp.0, b, &files(&script())),
        Err(FixtureError::Float)
    );
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
}

#[test]
fn s1a_fixtures_carry_no_plans_and_rewrites_refuse_unlisted_files() {
    let f = setup(&script());
    let mut files = f.files.clone();
    files.retain(|(name, _)| !matches!(*name, "plans.jsonl" | "ledger.jsonl"));
    let mut body = f.body.clone();
    body["kind"] = json!("s1a");
    let (dir, _) = write(&f.temp.0, body.clone(), &files).unwrap();
    assert_eq!(open(&dir, &f.data).unwrap().plans, None);
    fs::write(dir.join("unlisted"), b"extra").unwrap();
    assert_eq!(
        write(&f.temp.0, body, &files),
        Err(FixtureError::Unlisted("unlisted".into()))
    );
}

#[test]
fn validation_checks_sequence_then_time_then_fault_identity() {
    let mut lines = script();
    let fault = lines.last().unwrap().op.clone();
    lines[0].op = fault.clone();
    lines[1].op = fault;
    lines[1].seq = 2;
    lines[1].at_sample = -1;
    assert!(matches!(
        decode_script(&encode_script(&lines).unwrap()),
        Err(FixtureError::Seq(_))
    ));
    lines[1].seq = 1;
    assert_eq!(
        decode_script(&encode_script(&lines).unwrap()).unwrap_err(),
        FixtureError::Order { seq: 1 }
    );
    lines[1].at_sample = 0;
    assert!(matches!(
        decode_script(&encode_script(&lines).unwrap()),
        Err(FixtureError::DuplicateFault(_))
    ));
}

/// A hand-written manifest edit, as a generator other than `write` could
/// produce: rehashed and placed under its new id with the files it lists.
fn rehash(f: &Setup, root: &str, edit: impl FnOnce(&mut Value)) -> PathBuf {
    let mut v: Value =
        serde_json::from_slice(&fs::read(f.dir.join("manifest.json")).unwrap()).unwrap();
    edit(&mut v);
    let bytes = canonical(&v).unwrap();
    let root = f.temp.0.join(root);
    let dir = root.join(to_hex(&sha256(bytes.as_bytes())));
    fs::create_dir_all(&dir).unwrap();
    fs::write(root.join("comparators.json"), b"{}").unwrap();
    for entry in v["files"].as_array().unwrap() {
        let n = entry["name"].as_str().unwrap();
        fs::copy(f.dir.join(n), dir.join(n)).unwrap();
    }
    fs::write(dir.join("manifest.json"), bytes).unwrap();
    dir
}

fn malformed(e: FixtureError) -> bool {
    matches!(e, FixtureError::Malformed { .. })
}

#[test]
fn every_independent_check_fact_is_required() {
    let f = setup(&script());
    for key in REQUIRED_FACTS {
        let dir = rehash(&f, key, |v| {
            v.as_object_mut().unwrap().remove(key);
        });
        assert!(malformed(open(&dir, &f.data).unwrap_err()), "{key}");
        let mut body = f.body.clone();
        body.as_object_mut().unwrap().remove(key);
        assert!(
            malformed(write(&f.temp.0, body, &f.files).unwrap_err()),
            "{key}"
        );
    }
    for (outer, inner) in [
        ("reference", "argv"),
        ("reference", "normalized_ast_digest"),
        ("generator", "digest"),
    ] {
        let dir = rehash(&f, inner, |v| {
            v[outer].as_object_mut().unwrap().remove(inner);
        });
        assert!(
            malformed(open(&dir, &f.data).unwrap_err()),
            "{outer}.{inner}"
        );
    }
    let dir = rehash(&f, "r5_exact_string", |v| v["r5_exact"] = json!("yes"));
    assert!(malformed(open(&dir, &f.data).unwrap_err()));
}

#[test]
fn kind_decides_the_required_files() {
    let f = setup(&script());
    let drop = |name: &'static str| {
        move |v: &mut Value| {
            v["files"]
                .as_array_mut()
                .unwrap()
                .retain(|e| e["name"] != name)
        }
    };
    let dir = rehash(&f, "witness.jsonl", drop("witness.jsonl"));
    assert!(malformed(open(&dir, &f.data).unwrap_err()));
    let dir = rehash(&f, "s1a-with-plans", |v| v["kind"] = json!("s1a"));
    assert!(malformed(open(&dir, &f.data).unwrap_err()));
    let dir = rehash(&f, "negative", drop("ledger.jsonl"));
    assert!(open(&dir, &f.data).is_ok());
}

#[test]
fn data_entries_must_describe_their_content() {
    let f = setup(&script());
    let wave = f.body["data"][1]["name"].as_str().unwrap().to_owned();
    let cases: [(usize, &str, Value); 6] = [
        (0, "frames", json!(4)),
        (0, "channels", json!(1)),
        (0, "rate", json!(44100)),
        (0, "format", json!("f32")),
        (1, "format", json!("pcm")),
        (1, "frames", json!(2)),
    ];
    for (i, (entry, field, value)) in cases.into_iter().enumerate() {
        let dir = rehash(&f, &format!("data{i}"), |v| v["data"][entry][field] = value);
        let name = f.body["data"][entry]["name"].as_str().unwrap().to_owned();
        assert_eq!(
            open(&dir, &f.data).unwrap_err(),
            FixtureError::DataMismatch { name },
            "{field}"
        );
    }
    let renamed = format!("{}.f32", "0".repeat(64));
    fs::copy(f.data.join(&wave), f.data.join(&renamed)).unwrap();
    let dir = rehash(&f, "renamed", |v| {
        v["data"][1]["name"] = json!(renamed.clone())
    });
    assert_eq!(
        open(&dir, &f.data).unwrap_err(),
        FixtureError::DataMismatch { name: renamed }
    );
}

#[test]
fn unsorted_keys_are_not_canonical() {
    assert_eq!(
        decode_script(b"{\"seq\":0,\"op\":{\"clear_memory\":{}},\"at_sample\":0}\n").unwrap_err(),
        FixtureError::NotCanonical {
            file: "script.jsonl".into()
        }
    );
    assert!(decode_script(b"{\"at_sample\":0,\"op\":{\"clear_memory\":{}},\"seq\":0}\n").is_ok());
    let f = setup(&script());
    let path = f.dir.join("manifest.json");
    let text = String::from_utf8(fs::read(&path).unwrap()).unwrap();
    let unsorted = format!("{{\"z\":0,{}", &text[1..]);
    let dir = f.temp.0.join(to_hex(&sha256(unsorted.as_bytes())));
    fs::create_dir(&dir).unwrap();
    for (n, b) in directory(&f.dir) {
        fs::write(dir.join(n), b).unwrap();
    }
    fs::write(dir.join("manifest.json"), unsorted).unwrap();
    assert_eq!(
        open(&dir, &f.data).unwrap_err(),
        FixtureError::NotCanonical {
            file: "manifest.json".into()
        }
    );
}

fn decode_op(op: Value) -> Result<Vec<ScriptLine>, FixtureError> {
    let mut line = canonical(&json!({"seq": 0, "at_sample": 0, "op": op})).unwrap();
    line.push('\n');
    decode_script(line.as_bytes())
}

#[test]
fn zero_frame_blocks_and_negative_durations_are_refused() {
    let fault =
        |target: &str, f: Value| json!({"fault": {"fault_id": 1, "target": target, "fault": f}});
    for op in [
        json!({"block": {"frames": 0}}),
        fault("capture", json!({"blocks": {"frames": []}})),
        fault("capture", json!({"blocks": {"frames": [128, 0]}})),
        fault("capture", json!({"delay": {"block_seq": 0, "ns": -1}})),
        fault("clock", json!({"suspend": {"host_ns": -1}})),
        fault("output", json!({"latency": {"ns": -1}})),
    ] {
        assert!(malformed(decode_op(op.clone()).unwrap_err()), "{op}");
    }
    assert!(decode_op(json!({"block": {"frames": 1}})).is_ok());
    assert!(
        decode_op(fault(
            "capture",
            json!({"delay": {"block_seq": 0, "ns": 0}})
        ))
        .is_ok()
    );
}

#[test]
fn a_clean_fixture_refuses_a_cutoff_at_or_before_release() {
    let mut s = script();
    for l in &mut s {
        if let Op::Request(r) = &mut l.op {
            r.cutoff_sample = r.release_sample;
        }
    }
    let f = setup(&s);
    assert!(open(&f.dir, &f.data).is_ok());
    let dir = rehash(&f, "clean", |v| {
        v["kind"] = json!("s1a");
        v["files"]
            .as_array_mut()
            .unwrap()
            .retain(|e| !matches!(e["name"].as_str(), Some("plans.jsonl" | "ledger.jsonl")));
    });
    assert!(matches!(open(&dir, &f.data),
        Err(FixtureError::Malformed { file, what }) if file == "script.jsonl" && what.starts_with("cutoff")));
}

#[test]
fn the_horizon_is_parsed_and_bounds_the_script() {
    let f = setup(&script());
    assert_eq!(
        open(&f.dir, &f.data).unwrap().manifest.horizon_sample,
        1_000_000
    );
    let dir = rehash(&f, "no-horizon", |v| {
        v.as_object_mut().unwrap().remove("horizon_sample");
    });
    assert!(malformed(open(&dir, &f.data).unwrap_err()));
    let last = script().last().unwrap().at_sample;
    let dir = rehash(&f, "short-horizon", |v| {
        v["horizon_sample"] = json!(last - 1)
    });
    assert!(matches!(open(&dir, &f.data),
        Err(FixtureError::Malformed { what, .. }) if what.starts_with("line past horizon_sample")));
}

#[test]
fn the_capture_names_a_data_entry() {
    let f = setup(&script());
    assert_eq!(open(&f.dir, &f.data).unwrap().manifest.capture, "tape.wav");
    let wave = f.body["data"][1]["name"].as_str().unwrap().to_owned();
    let dir = rehash(&f, "capture-wave", |v| {
        v["capture"]["stream"] = json!(wave.clone())
    });
    assert_eq!(open(&dir, &f.data).unwrap().manifest.capture, wave);
    let dir = rehash(&f, "capture-missing", |v| {
        v["capture"]["stream"] = json!("gone.wav")
    });
    assert!(malformed(open(&dir, &f.data).unwrap_err()));
    let dir = rehash(&f, "capture-absent", |v| {
        v.as_object_mut().unwrap().remove("capture");
    });
    assert!(malformed(open(&dir, &f.data).unwrap_err()));
}

#[test]
fn the_horizon_bounds_the_events() {
    let f = setup(&script());
    let dir = rehash(&f, "events-horizon", |v| {
        v["horizon_sample"] = json!(500_000)
    });
    assert!(open(&dir, &f.data).is_ok());
    let dir = rehash(&f, "short-events-horizon", |v| {
        v["horizon_sample"] = json!(499_999)
    });
    assert!(matches!(open(&dir, &f.data),
        Err(FixtureError::Malformed { file, what })
            if file == "events.jsonl" && what == "event past horizon_sample (line 1)"));
    let mut files = f.files.clone();
    files.retain(|(n, _)| *n != "events.jsonl");
    files.push(("events.jsonl", b"{\"event\":1}\n".to_vec()));
    let root = f.temp.0.join("no-at");
    fs::create_dir(&root).unwrap();
    fs::write(root.join("comparators.json"), b"{}").unwrap();
    let (dir, _) = write(&root, f.body.clone(), &files).unwrap();
    assert!(malformed(open(&dir, &f.data).unwrap_err()));
}
