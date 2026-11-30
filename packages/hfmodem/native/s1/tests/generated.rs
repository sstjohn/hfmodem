// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

mod common;

use common::Temp;
use hfmodem_s1::{
    digest::{sha256, to_hex},
    fixture::{self, FixtureError, Kind, checks, s1b},
};
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

fn copy_dir(source: &Path, target: &Path) {
    fs::create_dir_all(target).unwrap();
    for entry in fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        assert!(entry.file_type().unwrap().is_file());
        fs::copy(entry.path(), target.join(entry.file_name())).unwrap();
    }
}

fn flip(path: &Path) -> Vec<u8> {
    let original = fs::read(path).unwrap();
    assert!(
        !original.is_empty(),
        "cannot flip a bit in {}",
        path.display()
    );
    let mut changed = original.clone();
    let index = changed.len() / 2;
    changed[index] ^= 1;
    fs::write(path, changed).unwrap();
    original
}

fn digest_mismatch(dir: &Path, data: &Path, name: &str) {
    assert!(
        matches!(fixture::open(dir, data), Err(FixtureError::DigestMismatch { name: n }) if n == name),
        "corruption of {name} was not refused as DigestMismatch"
    );
}

/// `dir` with one file replaced, the manifest rehashed over it and the ledger
/// digest it binds, under its new id: a perturbation the digests cannot
/// catch, only the S1b checks.
fn perturbed(root: &Path, dir: &Path, name: &str, edit: impl FnOnce(&mut Vec<Value>)) -> PathBuf {
    let mut lines: Vec<Value> = fs::read(dir.join(name))
        .unwrap()
        .split(|b| *b == b'\n')
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_slice(l).unwrap())
        .collect();
    edit(&mut lines);
    // A .json file is one canonical value with no trailing newline.
    let end = if name.ends_with(".jsonl") { "\n" } else { "" };
    let bytes: Vec<u8> = lines
        .iter()
        .flat_map(|l| (fixture::canonical(l).unwrap() + end).into_bytes())
        .collect();
    let mut m: Value =
        serde_json::from_slice(&fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    for f in m["files"].as_array_mut().unwrap() {
        if f["name"] == name {
            f["digest"] = json!(to_hex(&sha256(&bytes)));
            f["bytes"] = json!(bytes.len());
        }
    }
    if name == "ledger.jsonl" {
        m["opportunity_counts"]["ledger_digest"] = json!(to_hex(&sha256(&bytes)));
    }
    if m["fault_script"]["name"] == name {
        m["fault_script"]["digest"] = json!(to_hex(&sha256(&bytes)));
    }
    for check in m["independent_checks"]
        .as_object_mut()
        .into_iter()
        .flat_map(|o| o.values_mut())
    {
        if [checks::PCM_FILE, checks::LABELS_FILE].contains(&name)
            && check["receipt_hash"] == json!(to_hex(&sha256(&fs::read(dir.join(name)).unwrap())))
        {
            check["receipt_hash"] = json!(to_hex(&sha256(&bytes)));
        }
    }
    let body = fixture::canonical(&m).unwrap();
    let out = root.join(to_hex(&sha256(body.as_bytes())));
    copy_dir(dir, &out);
    fs::write(out.join(name), bytes).unwrap();
    fs::write(out.join("manifest.json"), body).unwrap();
    out
}

fn renumber(lines: &mut [Value]) {
    for (i, l) in lines.iter_mut().enumerate() {
        l["seq"] = json!(i);
    }
}

type Edit = Box<dyn Fn(&mut Vec<Value>)>;

/// Ledger perturbations a generated S1b fixture must refuse (S1b design §4.1).
fn s1b_perturbations(root: &Path, dir: &Path, data: &Path) {
    fn first<'a>(l: &'a mut [Value], tag: &str) -> &'a mut Value {
        l.iter_mut().find_map(|x| x["record"].get_mut(tag)).unwrap()
    }
    // The second case must reach the raster-contiguity check itself.
    let cases: [(&str, Edit, Option<&str>); 4] = [
        (
            "a dropped raster slot",
            Box::new(|l| {
                let i = l
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| x["record"].get("opportunity").is_some())
                    .nth(1)
                    .unwrap()
                    .0;
                l.remove(i);
                renumber(l);
            }),
            Some("a slot is missing"),
        ),
        (
            "a geometry one sample late",
            Box::new(|l| {
                let g = first(l, "geometry");
                g["D_sample"] = json!(g["D_sample"].as_i64().unwrap() + 1);
            }),
            None,
        ),
        (
            "an owed slot reclassified",
            Box::new(|l| first(l, "opportunity")["classification"] = json!("reference_ineligible")),
            None,
        ),
        (
            "a default swapped",
            Box::new(|l| {
                let o = first(l, "opportunity");
                o["default_capsule"] = json!(o["default_capsule"].as_u64().unwrap() + 1);
            }),
            None,
        ),
    ];
    for (what, edit, because) in cases {
        let copy = perturbed(root, dir, "ledger.jsonl", edit);
        let got = fixture::open(&copy, data);
        let refused = match (&got, because) {
            (Err(FixtureError::Malformed { what: w, .. }), Some(b)) => w.contains(b),
            (Err(FixtureError::Malformed { .. } | FixtureError::Seq(_)), None) => true,
            _ => false,
        };
        assert!(refused, "{what} in {}: {got:?}", dir.display());
    }
}

/// Receipts whose evidence no longer carries their status (S1b design §4.2).
fn check_perturbations(root: &Path, dir: &Path, data: &Path) {
    let cases: [(&str, &str, Edit); 3] = [
        (
            "a decode that differs from its claim",
            checks::PCM_FILE,
            Box::new(|l| {
                let w = &mut l[0]["waveforms"][0]["decoded"];
                w["invert"] = json!(!w["invert"].as_bool().unwrap());
            }),
        ),
        (
            "a waveform left undecoded",
            checks::PCM_FILE,
            Box::new(|l| {
                l[0]["waveforms"].as_array_mut().unwrap().pop();
            }),
        ),
        (
            "a label that fails",
            checks::LABELS_FILE,
            Box::new(|l| {
                let rows = l[0]["rows"].as_array_mut().unwrap();
                rows.push(json!({"ok": false}));
            }),
        ),
    ];
    for (what, name, edit) in cases {
        let copy = perturbed(root, dir, name, edit);
        let got = fixture::open(&copy, data);
        assert!(
            matches!(got, Err(FixtureError::Malformed { .. })),
            "{what} in {}: {got:?}",
            dir.display()
        );
    }
}

/// Fault-case perturbations (S1b design §4.1) the replay against the clean
/// fixture must refuse.
fn fault_perturbations(root: &Path, dir: &Path, data: &Path, s: &s1b::S1b) {
    let script = s.fault_script.as_ref().unwrap();
    let divergence = s
        .classification
        .as_ref()
        .unwrap()
        .divergence
        .unwrap()
        .raster_index;
    let raster = |x: &Value, tag: &str| x[tag]["opportunity_id"]["raster_index"].as_i64();
    let cases: [(&str, &str, Edit); 3] = [
        (
            "the fault no longer reaches its rows",
            &script.name,
            Box::new(|l| {
                let f = &mut l[0];
                if f["action"] == "gap" {
                    f["source_block_seq"] = json!(0);
                    f["samples"] = json!([0, 128]);
                } else {
                    f["delivery_delay_ns"] = json!(1);
                }
            }),
        ),
        (
            "the divergence selects its row",
            "plans.jsonl",
            Box::new(move |l| {
                let plan = l
                    .iter()
                    .find(|x| raster(x, "row") == Some(divergence))
                    .unwrap()["row"]["plan_id"]
                    .clone();
                let edge = l
                    .iter_mut()
                    .find(|x| raster(x, "edge") == Some(divergence))
                    .unwrap();
                edge["edge"]["selected"] = json!({"row": plan});
            }),
        ),
        (
            "a default-only row expects a fresh decode",
            "ledger.jsonl",
            Box::new(move |l| {
                let o = l
                    .iter_mut()
                    .filter_map(|x| x["record"].get_mut("opportunity"))
                    .find(|o| {
                        o["classification"] == "protocol_owed"
                            && o["opportunity_id"]["raster_index"].as_i64().unwrap() > divergence
                    })
                    .unwrap();
                o["useful_decode_expected"] = json!("fresh");
            }),
        ),
    ];
    for (what, name, edit) in cases {
        let copy = perturbed(root, dir, name, edit);
        let got = fixture::open(&copy, data);
        assert!(
            matches!(got, Err(FixtureError::Malformed { .. })),
            "{what} in {}: {got:?}",
            dir.display()
        );
    }
}

#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn generated_fixtures() {
    let root = env::var_os("HFMODEM_S1_FIXTURES").expect("HFMODEM_S1_FIXTURES must be set");
    let root = Path::new(&root);
    let data = env::var_os("HFMODEM_S1_DATA").expect("HFMODEM_S1_DATA must be set");
    let data = Path::new(&data);
    let mut dirs: Vec<_> = fs::read_dir(root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    assert!(
        !dirs.is_empty(),
        "HFMODEM_S1_FIXTURES contains no fixture directory"
    );
    for dir in dirs {
        let fixture =
            fixture::open(&dir, data).unwrap_or_else(|e| panic!("{}: {e:?}", dir.display()));
        assert_eq!(fixture.manifest.kind == Kind::S1b, fixture.s1b.is_some());
        let temp = Temp::new();
        // A fault case opens against its clean fixture beside it.
        if let Some(script) = fixture.s1b.as_ref().and_then(|s| s.fault_script.as_ref()) {
            let clean = to_hex(&script.clean_fixture_id);
            copy_dir(&root.join(&clean), &temp.0.join(&clean));
        }
        if let Some(s) = &fixture.s1b {
            let inventory =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/units/macos.json");
            assert_eq!(s.inventory_digest, sha256(&fs::read(inventory).unwrap()));
            fs::copy(
                root.join("comparators.json"),
                temp.0.join("comparators.json"),
            )
            .unwrap();
            s1b_perturbations(&temp.0, &dir, data);
            if s.checks.status["pcm"] == s1b::GateStatus::Passed {
                check_perturbations(&temp.0, &dir, data);
            }
            if s.fault_script.is_some() {
                fault_perturbations(&temp.0, &dir, data, s);
            }
        }
        let copied = temp.0.join(dir.file_name().unwrap());
        copy_dir(&dir, &copied);
        fs::copy(
            root.join("comparators.json"),
            temp.0.join("comparators.json"),
        )
        .unwrap();
        for file in &fixture.manifest.files {
            let path = copied.join(&file.name);
            // Empty streams have no bit to flip, so exercise their length guard.
            if file.bytes == 0 {
                fs::write(&path, [1u8]).unwrap();
                assert!(matches!(fixture::open(&copied, data),
                    Err(FixtureError::LengthMismatch { name }) if name == file.name));
                fs::write(&path, b"").unwrap();
                continue;
            }
            let original = flip(&path);
            digest_mismatch(&copied, data, &file.name);
            fs::write(path, original).unwrap();
        }
        let comparator = temp.0.join("comparators.json");
        let original = flip(&comparator);
        digest_mismatch(&copied, data, "comparators.json");
        fs::write(comparator, original).unwrap();
        let bad_data = temp.0.join("data");
        fs::create_dir(&bad_data).unwrap();
        for entry in &fixture.manifest.data {
            fs::copy(data.join(&entry.name), bad_data.join(&entry.name)).unwrap();
        }
        let tape = fixture
            .manifest
            .data
            .iter()
            .find(|d| d.format == "i16")
            .expect("generated fixture must list a tape");
        flip(&bad_data.join(&tape.name));
        digest_mismatch(&copied, &bad_data, &tape.name);
    }
}
