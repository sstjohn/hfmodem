// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::{fs, path::PathBuf};

use hfmodem_s1::{compare::*, fixture::canonical};
use serde_json::{Value, json};

const BOUNDED: [&str; 6] = [
    "Profile.p1",
    "Profile.wide",
    "Grid.excess",
    "Timing",
    "Acquire.offset_s",
    "Reply.weaker_db",
];

fn registry() -> Value {
    load_registry(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/comparators.json"
    ))
    .unwrap()
}

fn h(x: f64) -> Value {
    json!(format!("{:016x}", x.to_bits()))
}
fn key() -> Value {
    json!({"baud": 100, "onset": 0, "pass": 0, "polarity": 0, "start": 0})
}

fn synthetic() -> (Vec<Value>, Vec<Value>) {
    let control = json!({"errors": 0, "index": 1, "sense": 0});
    let outputs = [
        (
            "profile",
            json!({"p1": [h(0.0)], "wide": [h(0.0)], "centres": [h(0.0)]}),
        ),
        (
            "packet",
            json!({"memory_version": 1, "ops": [{"append": {"baud": 100, "copy_id": 1}}],
            "packet": {"baud": 100, "breakin": false, "combine_origin_bits": null, "header": 1,
                "inverted": false, "payload": "0123456789abcdef", "start": 0, "status": 0}}),
        ),
        (
            "grid",
            json!({"result": {"control": control, "excess": h(0.0),
            "position_s": h(0.0)}, "trials": 0}),
        ),
        ("timing", json!({"value": h(0.0)})),
        (
            "acquire",
            json!({"result": {"control": 1, "offset_s": h(0.0), "sense": 0}, "trials": 0}),
        ),
        (
            "rolling",
            json!({"observations": [{"acquired": false,
            "connect": {"callsign": "W9SSJ", "errors": 0, "inverted": false,
                "offset_hz": h(0.0), "variant": "normal"},
            "control": null, "kind": "p1_reply", "packet": null, "t_s": h(0.0),
            "reply": {"ms": h(0.0), "concurrency": h(0.0), "weaker_db": h(0.0)}}]}),
        ),
    ];
    let mut events = Vec::new();
    for (seq, (kind, output)) in outputs.into_iter().enumerate() {
        let mut second = key();
        second["onset"] = json!(1);
        events.push(json!({"seq": seq, "at_sample": seq, "event": {"verdict": {
            "bits_digest": "a".repeat(64), "decision_digest": "b".repeat(64),
            "id": {"connect_gen": 0, "ordinal": seq}, "kind": kind, "outputs": {kind: output},
            "selected": if kind == "packet" { vec![key(), second] } else { vec![] },
            "status": {"complete": {}}, "support": [0, 100],
            "trials": {"count": if kind == "packet" { 2 } else { 0 }, "digest": "c".repeat(64)}}}}));
    }
    events.push(json!({"seq": events.len(), "at_sample": 100,
        "event": {"eof_drained": {"final_sample": 100}}}));
    let witnesses = vec![json!({"id": events[0]["event"]["verdict"]["id"],
        "profile": {"floor": [h(1.0)], "l1": [h(1.0)]}})];
    (events, witnesses)
}

fn leaves(v: &Value, loc: &mut Vec<Location>, out: &mut Vec<(Vec<Location>, String, Value)>) {
    match v {
        Value::Object(o) => {
            for (k, child) in o {
                loc.push(Location::Key(k.clone()));
                leaves(child, loc, out);
                loc.pop();
            }
        }
        Value::Array(a) => {
            for (i, child) in a.iter().enumerate() {
                loc.push(Location::Index(i));
                leaves(child, loc, out);
                loc.pop();
            }
        }
        Value::Null => {}
        _ => {
            if let Some(path) = float_path(loc, v).unwrap() {
                out.push((loc.clone(), path.into(), v.clone()));
            }
        }
    }
}

fn assign(mut v: &mut Value, loc: &[Location], value: Value) {
    for k in loc {
        v = match k {
            Location::Key(k) => &mut v[k],
            Location::Index(i) => &mut v[*i],
        };
    }
    *v = value;
}

fn locate(events: &[Value], path: &str) -> (usize, Vec<Location>, Value) {
    locate_matching(events, path, false)
}

fn locate_matching(events: &[Value], path: &str, finite: bool) -> (usize, Vec<Location>, Value) {
    for (i, e) in events.iter().enumerate() {
        if let Some(v) = e["event"].get("verdict") {
            let mut out = Vec::new();
            leaves(&v["outputs"], &mut Vec::new(), &mut out);
            for (loc, found, raw) in out {
                if found == path && (!finite || number(&raw).unwrap().is_finite()) {
                    return (i, loc, raw);
                }
            }
        }
    }
    panic!("no {path}");
}

fn next_up(x: f64) -> f64 {
    if x == 0.0 {
        f64::from_bits(1)
    } else if x < 0.0 {
        f64::from_bits(x.to_bits() - 1)
    } else {
        f64::from_bits(x.to_bits() + 1)
    }
}

fn next_down(x: f64) -> f64 {
    -next_up(-x)
}

fn perturb(
    events: &[Value],
    witnesses: &[Value],
    registry: &Value,
    path: &str,
    outside: bool,
) -> Vec<Value> {
    let (i, loc, raw) = locate_matching(events, path, true);
    let reference = number(&raw).unwrap();
    let v = &events[i]["event"]["verdict"];
    let w = witnesses
        .iter()
        .find(|w| py_eq(&w["id"], &v["id"]))
        .map(|w| &w["profile"]);
    let index = match loc.last() {
        Some(Location::Index(i)) => Some(*i),
        _ => None,
    };
    let bound = float_bound(reference, &registry["paths"][path]["comparator"], w, index).unwrap();
    let mut value = reference + bound;
    if outside {
        value = next_up(value);
        while value - reference <= bound {
            value = next_up(value);
        }
    } else if value > reference {
        value = next_down(value);
    }
    let mut actual = events.to_vec();
    assign(
        &mut actual[i]["event"]["verdict"]["outputs"],
        &loc,
        h(value),
    );
    actual
}

#[test]
fn identity_and_digest_policy() {
    let (e, w) = synthetic();
    let mut a = e.clone();
    assert!(compare(&e, &a, &w, &registry()).unwrap().is_empty());
    a[0]["event"]["verdict"]["bits_digest"] = json!("d".repeat(64));
    assert!(compare(&e, &a, &w, &registry()).unwrap().is_empty());
}

#[test]
fn decision_perturbations() {
    let (e, w) = synthetic();
    for change in [
        "selected",
        "start",
        "trials",
        "decision_digest",
        "support",
        "id",
        "kind",
        "status",
        "trials_count",
        "drop",
        "extra",
    ] {
        let mut a = e.clone();
        let v = &mut a[1]["event"]["verdict"];
        let path = match change {
            "selected" => {
                v["selected"].as_array_mut().unwrap().reverse();
                "selected"
            }
            "start" => {
                v["selected"][0]["start"] = json!(1);
                "selected"
            }
            "trials" => {
                v["trials"]["digest"] = json!("d".repeat(64));
                "trials"
            }
            "trials_count" => {
                v["trials"]["count"] = json!(3);
                "trials"
            }
            "decision_digest" => {
                v["decision_digest"] = json!("d".repeat(64));
                change
            }
            "support" => {
                v["support"][0] = json!(1);
                change
            }
            "id" => {
                v["id"]["ordinal"] = json!(2);
                change
            }
            "kind" => {
                v["kind"] = json!("rolling");
                change
            }
            "status" => {
                v["status"] = json!({"cancelled": {}});
                change
            }
            "drop" => {
                a.remove(1);
                "event"
            }
            "extra" => {
                a.push(a.last().unwrap().clone());
                "event"
            }
            _ => unreachable!(),
        };
        let m = compare(&e, &a, &w, &registry()).unwrap();
        assert!(!m.is_empty(), "{change}");
        if change != "drop" && change != "extra" {
            assert!(m.iter().any(|m| m.path == path
                && m.reason == "exact verdict field differs"
                && m.request_id == e[1]["event"]["verdict"]["id"]));
        }
    }
}

#[test]
fn bounded_exact_and_nonfinite_values() {
    let r = registry();
    for path in FLOAT_PATHS {
        let (e, w) = synthetic();
        if BOUNDED.contains(&path) {
            let inside = perturb(&e, &w, &r, path, false);
            assert!(compare(&e, &inside, &w, &r).unwrap().is_empty(), "{path}");
            let outside = perturb(&e, &w, &r, path, true);
            assert!(
                compare(&e, &outside, &w, &r)
                    .unwrap()
                    .iter()
                    .any(|m| m.reason == format!("{path} comparator failed")),
                "{path}"
            );
        } else {
            let (i, loc, raw) = locate(&e, path);
            let mut a = e.clone();
            assign(
                &mut a[i]["event"]["verdict"]["outputs"],
                &loc,
                h(next_up(number(&raw).unwrap())),
            );
            assert!(!compare(&e, &a, &w, &r).unwrap().is_empty(), "{path}");
        }
        for raw in ["7ff8000000000001", "7ff0000000000000", "fff0000000000000"] {
            let mut e = e.clone();
            let (i, loc, _) = locate(&e, path);
            assign(&mut e[i]["event"]["verdict"]["outputs"], &loc, json!(raw));
            assert!(compare(&e, &e, &w, &r).unwrap().is_empty());
            let mut a = e.clone();
            assign(
                &mut a[i]["event"]["verdict"]["outputs"],
                &loc,
                json!("7ff8000000000002"),
            );
            assert!(!compare(&e, &a, &w, &r).unwrap().is_empty());
        }
    }
}

#[test]
fn rendering_and_optional_float() {
    let (mut e, w) = synthetic();
    let (i, loc, _) = locate(&e, "Reply.weaker_db");
    assign(
        &mut e[i]["event"]["verdict"]["outputs"],
        &loc,
        h(0.05 - 1e-12),
    );
    let mut a = e.clone();
    assign(
        &mut a[i]["event"]["verdict"]["outputs"],
        &loc,
        h(0.05 + 1e-12),
    );
    assert!(!compare(&e, &a, &w, &registry()).unwrap().is_empty());
    for (x, rendered) in [
        (0.25, "0.2"),
        (-0.25, "-0.2"),
        (0.75, "0.8"),
        (-0.0, "-0.0"),
    ] {
        assert_eq!(format!("{x:.1}"), rendered);
        assign(&mut e[i]["event"]["verdict"]["outputs"], &loc, h(x));
        assert!(compare(&e, &e, &w, &registry()).unwrap().is_empty());
    }
    assign(&mut e[i]["event"]["verdict"]["outputs"], &loc, h(1e300));
    assert!(compare(&e, &e, &w, &registry()).unwrap().is_empty());
    let (e, w) = synthetic();
    let mut a = e.clone();
    a[3]["event"]["verdict"]["outputs"]["timing"]["value"] = Value::Null;
    assert!(
        compare(&e, &a, &w, &registry())
            .unwrap()
            .iter()
            .any(|m| m.reason == "optional float differs")
    );
}

fn value_error(result: Result<Vec<Mismatch>, CompareError>, text: &str) {
    assert!(
        matches!(result, Err(CompareError::Value(ref s)) if s.starts_with(text)),
        "{result:?}"
    );
}

#[test]
fn witness_validation_unknown_floats_and_lengths() {
    let (e, w) = synthetic();
    let r = registry();
    for floor in [0.0, 128.0 * EPS, f64::NAN] {
        let mut w = w.clone();
        w[0]["profile"]["floor"][0] = h(floor);
        value_error(compare(&e, &e, &w, &r), "invalid profile witness:");
    }
    value_error(compare(&e, &e, &[], &r), "profile witness count differs");
    let mut w2 = w.clone();
    w2[0]["id"]["ordinal"] = json!(1);
    value_error(compare(&e, &e, &w2, &r), "profile witness id differs");
    w2 = w.clone();
    w2[0]["profile"]["floor"] = json!([]);
    value_error(compare(&e, &e, &w2, &r), "profile witness lengths differ");
    for expected_side in [true, false] {
        let mut a = e.clone();
        a[0]["event"]["verdict"]["outputs"]["profile"]["unknown"] = h(0.0);
        let result = if expected_side {
            compare(&a, &e, &w, &r)
        } else {
            compare(&e, &a, &w, &r)
        };
        value_error(result, "unmapped float path:");
    }
    for field in ["p1", "wide", "centres"] {
        let mut a = e.clone();
        a[0]["event"]["verdict"]["outputs"]["profile"][field]
            .as_array_mut()
            .unwrap()
            .push(h(0.0));
        assert!(
            compare(&e, &a, &w, &r)
                .unwrap()
                .iter()
                .any(|m| m.reason == "array length differs")
        );
    }
}

#[test]
fn python_equality_and_malformed_inputs() {
    assert!(py_eq(&json!({"x": [true, false]}), &json!({"x": [1, 0]})));
    let r = registry();
    let (e, w) = synthetic();
    let mut a = e.clone();
    a[1]["event"]["verdict"]["outputs"]["packet"]["packet"]["header"] = json!(true);
    assert!(
        compare(&e, &a, &w, &r)
            .unwrap()
            .iter()
            .any(|m| m.reason == "exact field differs")
    );
    a = e.clone();
    a[1]["event"]["verdict"]["selected"][0]["pass"] = json!(false);
    assert!(compare(&e, &a, &w, &r).unwrap().is_empty());
    let e = vec![json!({"seq": 0, "at_sample": 0, "event": {"selection": {"plan_id": true}}})];
    let mut a = e.clone();
    a[0]["event"]["selection"]["plan_id"] = json!(1);
    assert!(compare(&e, &a, &[], &r).unwrap().is_empty());
    let (mut e, w) = synthetic();
    e[1]["event"]["verdict"]
        .as_object_mut()
        .unwrap()
        .remove("id");
    assert!(matches!(
        compare(&e, &e, &w, &r),
        Err(CompareError::Malformed(_))
    ));
    e[1].as_object_mut().unwrap().remove("event");
    assert!(matches!(
        compare(&e, &e, &w, &r),
        Err(CompareError::Malformed(_))
    ));
}

#[test]
fn float_locations_and_missing_operands() {
    let loc = vec![
        Location::Key("profile".into()),
        Location::Key("p1".into()),
        Location::Index(3),
    ];
    assert_eq!(float_path(&loc, &h(0.0)).unwrap(), Some("Profile.p1"));
    for field in ["payload", "callsign", "variant", "source", "kind"] {
        assert_eq!(
            float_path(&[Location::Key(field.into())], &h(0.0)).unwrap(),
            None
        );
    }
    assert_eq!(
        float_path(&[], &h(0.0)),
        Err(CompareError::Value("unmapped float path: ()".into()))
    );
    assert_eq!(
        number(&Value::Null),
        Err(CompareError::Value("invalid f64 bits: None".into()))
    );
    assert_eq!(
        number(&json!(true)),
        Err(CompareError::Value("invalid f64 bits: True".into()))
    );
    let r = registry();
    let c = &r["paths"]["Profile.p1"]["comparator"];
    assert!(matches!(
        float_bound(0.0, c, None, Some(0)),
        Err(CompareError::Malformed(_))
    ));
    assert!(matches!(
        float_bound(0.0, c, Some(&json!({"floor": [], "l1": []})), Some(0)),
        Err(CompareError::Malformed(_))
    ));
}

#[test]
fn every_nonverdict_event_compares_in_full() {
    for (tag, body) in [
        (
            "disposition",
            json!({"id": {"connect_gen": 0, "ordinal": 1}, "kind": "committed"}),
        ),
        (
            "emission",
            json!({"frames": 1, "sample_start": 0,
            "waveform": "a".repeat(64), "what": "reply"}),
        ),
        ("reset", json!({"connect_gen": 1, "start": 0})),
        ("selection", json!({"plan_id": 1})),
        ("divergence", json!({"path_id": 1})),
        ("fault_seen", json!({"fault_id": 1})),
        ("eof_drained", json!({"final_sample": 1})),
    ] {
        let e = vec![json!({"seq": 0, "at_sample": 0, "event": {tag: body}})];
        assert!(compare(&e, &e, &[], &registry()).unwrap().is_empty());
        for extra in [false, true] {
            let mut a = e.clone();
            if extra {
                a[0]["event"][tag]["extra"] = json!(1);
            } else {
                a[0]["at_sample"] = json!(1);
            }
            let m = compare(&e, &a, &[], &registry()).unwrap();
            assert_eq!(m.len(), 1);
            assert_eq!(m[0].path, "event");
            assert_eq!(m[0].reason, "non-verdict event differs");
        }
    }
}

#[test]
fn registry_refusals_and_canonical_lines() {
    let root = std::env::temp_dir().join(format!("s1-compare-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let path = root.join("registry.json");
    for case in [
        "missing",
        "unknown",
        "float",
        "noncanonical",
        "newline",
        "kind",
        "params",
        "version",
        "nan",
        "bool_version",
        "bool_eps",
        "bool_decimals",
        "extra_params",
    ] {
        let mut r = registry();
        match case {
            "missing" => {
                r["paths"].as_object_mut().unwrap().remove("Timing");
            }
            "unknown" => r["paths"]["Unknown"] = r["paths"]["Timing"].clone(),
            "float" => r["extra"] = json!(1.0),
            "kind" => r["paths"]["Timing"]["comparator"] = json!({"relative": {}}),
            "params" => r["paths"]["Timing"]["comparator"] = json!({"abs": {"bound": h(-1.0)}}),
            "version" => r["schema_version"] = json!(2),
            "bool_version" => r["schema_version"] = json!(true),
            "bool_eps" => {
                r["paths"]["Profile.p1"]["comparator"]["hann_bin_bound"]["bin_eps"] = json!(true)
            }
            "bool_decimals" => {
                r["paths"]["Reply.weaker_db"]["comparator"]["abs_and_rendering"]["decimals"] =
                    json!(true)
            }
            "extra_params" => r["paths"]["Timing"]["comparator"]["abs"]["extra"] = json!(1),
            _ => {}
        }
        let mut raw = serde_json::to_vec(&r).unwrap();
        match case {
            "noncanonical" => raw.insert(0, b' '),
            "newline" => raw.push(b'\n'),
            "nan" => raw = b"{\"extra\":NaN}".to_vec(),
            _ => {}
        }
        fs::write(&path, raw).unwrap();
        assert!(
            matches!(load_registry(&path), Err(CompareError::Value(_))),
            "{case}"
        );
    }
    fs::write(&path, canonical(&json!({"a": 1})).unwrap()).unwrap();
    assert!(
        matches!(read_lines(&path), Err(CompareError::Value(s)) if s.ends_with("missing final newline"))
    );
    fs::write(&path, b"{\"a\":1}\n").unwrap();
    assert_eq!(read_lines(&path).unwrap(), vec![json!({"a": 1})]);
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES, run with --ignored"]
fn generated_comparison_and_perturbations() {
    let root = PathBuf::from(std::env::var_os("HFMODEM_S1_FIXTURES").expect("fixture root"));
    let r = load_registry(root.join("comparators.json")).unwrap();
    let mut count = 0;
    for entry in fs::read_dir(root).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        let e = read_lines(dir.join("events.jsonl")).unwrap();
        let w = read_lines(dir.join("witness.jsonl")).unwrap();
        assert!(compare(&e, &e, &w, &r).unwrap().is_empty());
        let packet = e
            .iter()
            .position(|e| e["event"]["verdict"]["kind"] == "packet")
            .expect("packet verdict");
        let mut a = e.clone();
        let selected = a[packet]["event"]["verdict"]["selected"]
            .as_array_mut()
            .unwrap();
        if selected.is_empty() {
            selected.push(key());
        } else {
            selected.reverse();
            if *selected
                == *e[packet]["event"]["verdict"]["selected"]
                    .as_array()
                    .unwrap()
            {
                let start = selected[0]["start"].as_i64().unwrap();
                selected[0]["start"] = json!(start + 1);
            }
        }
        assert!(!compare(&e, &a, &w, &r).unwrap().is_empty());
        let trial = e
            .iter()
            .position(|e| {
                e["event"]["verdict"]["trials"]["count"]
                    .as_u64()
                    .is_some_and(|n| n > 0)
            })
            .unwrap_or(packet);
        let mut a = e.clone();
        let digest = a[trial]["event"]["verdict"]["trials"]["digest"]
            .as_str()
            .unwrap();
        let changed = format!(
            "{:x}{}",
            u8::from_str_radix(&digest[..1], 16).unwrap() ^ 1,
            &digest[1..]
        );
        a[trial]["event"]["verdict"]["trials"]["digest"] = json!(changed);
        assert!(!compare(&e, &a, &w, &r).unwrap().is_empty());
        let mut target = None;
        for event in &e {
            if let Some(v) = event["event"].get("verdict") {
                let mut found = Vec::new();
                leaves(&v["outputs"], &mut Vec::new(), &mut found);
                target = found
                    .into_iter()
                    .find(|(_, p, raw)| {
                        BOUNDED.contains(&p.as_str()) && number(raw).unwrap().is_finite()
                    })
                    .map(|(_, p, _)| p);
                if target.is_some() {
                    break;
                }
            }
        }
        let path = target.expect("finite bounded value");
        let a = perturb(&e, &w, &r, &path, true);
        assert!(!compare(&e, &a, &w, &r).unwrap().is_empty());
        count += 1;
    }
    assert!(count > 0);
}
