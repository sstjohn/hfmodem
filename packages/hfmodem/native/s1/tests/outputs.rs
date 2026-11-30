// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::{fs, path::PathBuf};

use hfmodem_engine::{
    boundary::*,
    p1::{OutputDigests, TrialRows},
    receive::work,
};
use hfmodem_s1::{
    compare::read_lines,
    digest::{sha256, to_hex},
    outputs::*,
};
use serde_json::{Value, json};

#[path = "../../engine/test-support/fingerprint.rs"]
mod fingerprint;
use fingerprint::Fingerprint;

fn numeric_reference(name: &str, f: &Fingerprint) {
    let reference = include_str!("outputs_float_references.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} ")))
        .unwrap();
    Fingerprint::check_lines(&f.line(), reference);
}

fn profile_fingerprint(o: &RxOutputs) -> Fingerprint {
    let mut f = Fingerprint::new();
    match o {
        RxOutputs::Profile { p1, wide, centres } => {
            p1.iter()
                .chain(wide)
                .chain(centres)
                .for_each(|v| f.push(*v));
        }
        RxOutputs::Rolling(observations) => {
            for o in observations {
                f.push(o.t_s);
                if let Some(r) = o.reply {
                    for v in [r.ms, r.concurrency, r.weaker_db] {
                        f.push(v);
                    }
                }
            }
        }
        _ => panic!("expected numerical output fixture"),
    }
    f
}

fn h(x: f64) -> String {
    format!("{:016x}", x.to_bits())
}

fn packet() -> Value {
    json!({"payload": "0123456789abcdef", "status": 1, "header": 2, "baud": 200,
        "inverted": true, "breakin": false, "start": -5, "combine_origin_bits": null})
}

fn control() -> Value {
    json!({"index": 1, "errors": 2, "sense": 0})
}

fn bounded() -> Bounded {
    Bounded::from_registry(&json!({"paths": {
        "Profile.p1": {"comparator": {"hann_bin_bound": {}}},
        "Profile.wide": {"comparator": {"hann_bin_bound": {}}},
        "Profile.centres": {"comparator": {"exact": {}}},
        "Timing": {"comparator": {"abs": {}}}
    }}))
    .unwrap()
}

fn round_trip(v: Value) {
    let o = from_json(&v).unwrap();
    assert_eq!(to_json(&o), v);
}

#[test]
fn trial_digest_vectors() {
    assert_eq!(
        to_hex(&trial_digest(&[])),
        "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"
    );
    let rows = [
        TrialRow {
            key: CandidateKey {
                pass: 1,
                baud: 200,
                onset: 3,
                polarity: 1,
                start: -5,
            },
            reasons: 5,
            selection: TrialSelection::Rejected,
        },
        TrialRow {
            key: CandidateKey {
                pass: 0,
                baud: 100,
                onset: 0,
                polarity: 0,
                start: 120,
            },
            reasons: 0,
            selection: TrialSelection::Selected,
        },
        TrialRow {
            key: CandidateKey {
                pass: 2,
                baud: 100,
                onset: 7,
                polarity: 0,
                start: 9,
            },
            reasons: 0,
            selection: TrialSelection::DiscardedAfterFirst,
        },
    ];
    assert_eq!(
        to_hex(&trial_digest(&rows)),
        "761452af9793239d9392d7fdb504b9e04ddb69e93b9f362c22884a3546566b71"
    );
}

#[test]
fn every_output_and_option_round_trips() {
    round_trip(json!({"profile": {"p1": [h(-0.0), "7ff8000000000001"],
        "wide": [h(f64::INFINITY)], "centres": []}}));
    for start in [json!(-5), Value::Null] {
        let mut p = packet();
        p["start"] = start;
        p["combine_origin_bits"] = json!(16);
        round_trip(json!({"packet": {"packet": p, "ops": [
            {"append": {"baud": 100, "copy_id": 1}},
            {"eviction": {"baud": 200, "copy_id": u64::MAX}}, {"clear": {}}],
            "memory_version": 3}}));
    }
    round_trip(json!({"packet": {"packet": packet(), "ops": [], "memory_version": 0}}));
    round_trip(json!({"packet": {"packet": null, "ops": [], "memory_version": 0}}));
    for source in [json!("anchor"), json!("head"), Value::Null] {
        round_trip(json!({"control": {"control": control(), "source": source}}));
    }
    round_trip(json!({"control": {"control": null, "source": null}}));
    round_trip(
        json!({"grid": {"result": {"control": control(), "position_s": h(0.5),
        "excess": h(1.0)}, "trials": 4}}),
    );
    round_trip(json!({"grid": {"result": null, "trials": 0}}));
    round_trip(
        json!({"acquire": {"result": {"control": 4, "offset_s": h(-0.5), "sense": 1},
        "trials": 2}}),
    );
    round_trip(json!({"acquire": {"result": null, "trials": 0}}));
    round_trip(json!({"timing": {"value": h(1.0)}}));
    round_trip(json!({"timing": {"value": null}}));
    round_trip(json!({"rolling": {"observations": []}}));
    for kind in [
        "cs",
        "unassigned",
        "search",
        "connect",
        "call_b",
        "packet",
        "fsk",
        "p1_reply",
    ] {
        for present in [false, true] {
            round_trip(
                json!({"rolling": {"observations": [{"kind": kind, "t_s": h(-0.0),
                "acquired": present, "control": if present { control() } else { Value::Null },
                "connect": if present { json!({"variant": "normal", "callsign": "W9SSJ",
                    "inverted": true, "offset_hz": h(3.0), "errors": 4}) } else { Value::Null },
                "packet": if present { packet() } else { Value::Null },
                "reply": if present { json!({"ms": h(2.0), "concurrency": h(3.0),
                    "weaker_db": h(4.0)}) } else { Value::Null }}]}}),
            );
        }
    }
}

#[test]
fn bounded_encoding_keeps_shape_and_exact_values() {
    let base = json!({"profile": {"p1": [h(1.0)], "wide": [h(2.0)], "centres": [h(3.0)]}});
    let encode_value = |v: &Value| encode(&from_json(v).unwrap(), &bounded());
    let decision = encode_value(&base);
    let mut changed = base.clone();
    changed["profile"]["p1"][0] = json!(h(1.5));
    assert_eq!(decision, encode_value(&changed));
    assert_ne!(
        encode(&from_json(&base).unwrap(), &Bounded::none()),
        encode(&from_json(&changed).unwrap(), &Bounded::none())
    );
    changed["profile"]["centres"][0] = json!(h(3.5));
    assert_ne!(decision, encode_value(&changed));
    changed = base.clone();
    changed["profile"]["p1"] = json!([]);
    assert_ne!(decision, encode_value(&changed));
    assert_ne!(
        encode_value(&json!({"timing": {"value": null}})),
        encode_value(&json!({"timing": {"value": h(0.0)}}))
    );
    assert_eq!(
        encode_value(&json!({"timing": {"value": h(0.0)}})),
        vec![5, 1]
    );
    let o = from_json(&base).unwrap();
    numeric_reference("bounded-profile", &profile_fingerprint(&o));
    // Check the digester's exact contract using integer/bit outputs only.
    let o = from_json(&json!({"packet": {"packet": packet(), "ops": [], "memory_version": 0}}))
        .unwrap();
    let mut digester = Digester::new(bounded());
    let d = work::complete(digester.digests(Some(&o), TrialRows::lent()));
    assert_eq!(d.decision, sha256(&encode(&o, &bounded())));
    assert_eq!(d.bits, sha256(&encode(&o, &Bounded::none())));
    assert_eq!(d.trials, trial_digest(&[]));
    let d = work::complete(digester.digests(None, TrialRows::lent()));
    assert_eq!(d.decision, sha256(b""));
    assert_eq!(d.bits, sha256(b""));
    assert_eq!(d.trials, trial_digest(&[]));
}

/// Polls `f` to its end; the polls it took.
fn polled<F: std::future::Future>(f: F) -> (F::Output, usize) {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    for polls in 1.. {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return (v, polls);
        }
    }
    unreachable!()
}

#[test]
fn large_numeric_outputs_match_tolerant_references() {
    let values: Vec<f64> = (0..20_000).map(|i| f64::from(i) * 0.37).collect();
    let profile = RxOutputs::Profile {
        p1: values.clone(),
        wide: values.clone(),
        centres: values,
    };
    let reply = Observation {
        t_s: 0.5,
        kind: ObservationKind::P1Reply,
        control: None,
        acquired: false,
        connect: None,
        packet: None,
        reply: Some(Reply {
            ms: 1.0,
            concurrency: 2.0,
            weaker_db: 3.0,
        }),
    };
    let rolling = RxOutputs::Rolling(vec![reply; 1000]);
    for (name, o) in [("large-profile", profile), ("large-rolling", rolling)] {
        let decoded = from_json(&to_json(&o)).unwrap();
        numeric_reference(name, &profile_fingerprint(&decoded));
    }
}

#[test]
fn large_profile_digests_a_chunk_a_poll_to_the_encodings_hash() {
    let values: Vec<f64> = (0..20_000).map(|i| f64::from(i) * 0.37).collect();
    let profile = RxOutputs::Profile {
        p1: values.clone(),
        wide: values.clone(),
        centres: values,
    };
    let bounded = bounded();
    let mut digester = Digester::new(bounded.clone());
    let (d, polls) = polled(digester.digests(Some(&profile), TrialRows::lent()));
    // Compare bytes encoded in this run, never a stored hash of float samples.
    let decision = encode(&profile, &bounded);
    let bits = encode(&profile, &Bounded::none());
    assert_eq!(d.decision, sha256(&decision));
    assert_eq!(d.bits, sha256(&bits));
    assert_eq!(d.trials, trial_digest(&[]));
    let chunks = decision.len() / 4096 + bits.len() / 4096;
    assert!(
        (chunks - 2..=chunks + 3).contains(&polls),
        "{polls} polls, {chunks} chunks"
    );
}

#[test]
fn output_fingerprint_rejects_a_changed_sample_block() {
    let mut values: Vec<f64> = (0..20_000).map(|i| f64::from(i) * 0.37).collect();
    let f = |values: &[f64]| {
        let mut f = Fingerprint::new();
        values.iter().for_each(|v| f.push(*v));
        f
    };
    let reference = f(&values);
    for v in &mut values[10_000..10_048] {
        *v *= 1.001;
    }
    assert!(!f(&values).matches(&reference));
}

#[test]
fn large_discrete_outputs_digest_a_chunk_a_poll_to_the_encodings_hash() {
    // The decision stream omits t_s; every retained byte describes integers,
    // bits or shape. The full numeric stream is checked above by fingerprint.
    let bounded = Bounded::from_registry(&json!({"paths": {
        "Observation.t_s": {"comparator": {"abs": {}}}
    }}))
    .unwrap();
    let observation = Observation {
        t_s: 0.5,
        kind: ObservationKind::Packet,
        control: None,
        acquired: false,
        connect: None,
        reply: None,
        packet: Some(
            match from_json(
                &json!({"packet": {"packet": packet(), "ops": [], "memory_version": 0}}),
            )
            .unwrap()
            {
                RxOutputs::Packet {
                    packet: Some(p), ..
                } => p,
                _ => unreachable!(),
            },
        ),
    };
    let o = RxOutputs::Rolling(vec![observation; 1000]);
    let mut digester = Digester::new(bounded.clone());
    let (d, polls) = polled(digester.digests(Some(&o), TrialRows::lent()));
    let decision = encode(&o, &bounded);
    assert_eq!(d.decision, sha256(&decision));
    let chunks = decision.len() / 4096 + encode(&o, &Bounded::none()).len() / 4096;
    assert!(
        (chunks - 2..=chunks + 3).contains(&polls),
        "{polls} polls, {chunks} chunks"
    );
}

#[test]
fn strict_json_refusals() {
    for v in [
        json!(null),
        json!({}),
        json!({"unknown": {}}),
        json!({"timing": {"value": null, "extra": 0}}),
        json!({"timing": {}}),
        json!({"timing": {"value": 1.0}}),
        json!({"timing": {"value": "FFFFFFFFFFFFFFFF"}}),
        json!({"timing": {"value": "000000000000000g"}}),
        json!({"timing": {"value": "00"}}),
        json!({"timing": {"value": false}}),
        json!({"control": {"control": {"index": 256, "errors": 0, "sense": 0}, "source": null}}),
        json!({"control": {"control": null, "source": "unknown"}}),
        json!({"packet": {"packet": null, "ops": [{"clear": {"extra": 1}}], "memory_version": 0}}),
        json!({"packet": {"packet": null, "ops": vec![json!({"clear": {}}); 65], "memory_version": 0}}),
        json!({"profile": {"p1": vec![h(0.0); PROFILE_FRAMES_MAX + 1], "wide": [], "centres": []}}),
        json!({"rolling": {"observations": vec![Value::Null; OBSERVATIONS_MAX + 1]}}),
    ] {
        assert!(from_json(&v).is_err(), "accepted {v}");
    }
    for (field, value) in [
        ("payload", json!("zz")),
        ("payload", json!("00".repeat(65))),
        ("baud", json!(-1)),
        ("baud", json!(true)),
        ("status", json!(256)),
        ("inverted", json!(1)),
        ("start", json!(u64::MAX)),
        ("combine_origin_bits", json!(256)),
    ] {
        let mut p = packet();
        p[field] = value;
        assert!(
            from_json(&json!({"packet": {"packet": p, "ops": [], "memory_version": 0}})).is_err()
        );
    }
}

#[test]
fn observation_tags_text_capacities_and_nested_fields_are_checked() {
    let base = json!({"t_s": h(0.0), "kind": "connect", "control": null,
        "acquired": false, "connect": {"variant": "normal", "callsign": "W9SSJ",
            "inverted": false, "offset_hz": h(0.0), "errors": 0},
        "packet": null, "reply": null});
    for (field, value) in [("variant", "v".repeat(25)), ("callsign", "x".repeat(17))] {
        let mut observation = base.clone();
        observation["connect"][field] = json!(value);
        assert!(from_json(&json!({"rolling": {"observations": [observation]}})).is_err());
    }
    for (field, value) in [
        ("kind", json!("unknown")),
        ("acquired", json!(0)),
        ("reply", json!({"ms": h(0.0), "concurrency": h(0.0)})),
        (
            "control",
            json!({"index": 0, "errors": 0, "sense": 0, "extra": 1}),
        ),
    ] {
        let mut observation = base.clone();
        observation[field] = value;
        assert!(from_json(&json!({"rolling": {"observations": [observation]}})).is_err());
    }
    let mut observation = base;
    observation["connect"]["extra"] = json!(1);
    assert!(from_json(&json!({"rolling": {"observations": [observation]}})).is_err());
    assert!(
        from_json(&json!({"packet": {"packet": null,
        "ops": [{"unknown": {"baud": 100, "copy_id": 0}}], "memory_version": 0}}))
        .is_err()
    );
    assert!(from_json(&json!({"timing": {"value": null}, "profile": {}})).is_err());
}

#[test]
fn verdict_event_body() {
    let zero = sha256(b"");
    let mut v = RxVerdict {
        seq: 4,
        id: RequestId::new(2, 3),
        status: RxStatus::Complete,
        support: SampleRange::new(-1, 20).unwrap(),
        support_epochs: Epochs::default(),
        selected: [CandidateKey {
            pass: 1,
            baud: 200,
            onset: 3,
            polarity: 1,
            start: -5,
        }]
        .into_iter()
        .collect(),
        trials: TrialSummary {
            count: 0,
            digest: trial_digest(&[]),
        },
        outputs: OutputsRef {
            slot: 0,
            generation: 0,
        },
        decision_digest: zero,
        bits_digest: zero,
        counters: WorkCounters::default(),
    };
    let o = RxOutputs::Timing(Some(0.0));
    let value = verdict_json(&v, "timing", Some(&o));
    assert_eq!(
        value,
        json!({"id": {"connect_gen": 2, "ordinal": 3}, "kind": "timing",
        "status": {"complete": {}}, "support": [-1, 20], "outputs": {"timing": {"value": h(0.0)}},
        "selected": [{"pass": 1, "baud": 200, "onset": 3, "polarity": 1, "start": -5}],
        "trials": {"count": 0, "digest": to_hex(&trial_digest(&[]))},
        "decision_digest": to_hex(&zero), "bits_digest": to_hex(&zero)})
    );
    for (status, expected) in [
        (RxStatus::Stale, json!({"stale": {}})),
        (RxStatus::Cancelled, json!({"cancelled": {}})),
        (
            RxStatus::Incomplete {
                missing: SampleRange::new(5, 7).unwrap(),
            },
            json!({"incomplete": {"missing": [5, 7]}}),
        ),
    ] {
        v.status = status;
        let value = verdict_json(&v, "timing", None);
        assert_eq!(value["status"], expected);
        assert!(value["outputs"].is_null());
    }
}

#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES, run with --ignored"]
fn generated_outputs() {
    let root = PathBuf::from(std::env::var_os("HFMODEM_S1_FIXTURES").expect("fixture root"));
    let registry: Value =
        serde_json::from_slice(&fs::read(root.join("comparators.json")).unwrap()).unwrap();
    let bounded = Bounded::from_registry(&registry).unwrap();
    let mut count = 0;
    for entry in fs::read_dir(root).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        for e in read_lines(dir.join("events.jsonl")).unwrap() {
            if let Some(v) = e["event"].get("verdict") {
                let o = from_json(&v["outputs"]).unwrap();
                assert_eq!(to_json(&o), v["outputs"]);
                // These are wire-format round trips, not numerical regressions.
                // Only discrete output variants use exact digest assertions.
                if matches!(o, RxOutputs::Packet { .. } | RxOutputs::Control { .. }) {
                    assert_eq!(to_hex(&sha256(&encode(&o, &bounded))), v["decision_digest"]);
                    assert_eq!(
                        to_hex(&sha256(&encode(&o, &Bounded::none()))),
                        v["bits_digest"]
                    );
                }
                count += 1;
            }
        }
    }
    assert!(count > 0);
}
