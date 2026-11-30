// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! A short paced smoke on the generated IRS episodes (S1b design §6): about
//! nine seconds of tape each on host time, judged by what the run decides and
//! publishes, never by its timing margins. A smoke campaign carries no timing
//! evidence, so it runs diagnostic.
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use hfmodem_s1::{
    bounds,
    digest::{sha256, to_hex},
    fixture,
};
use hfmodem_s1b::campaign;
use serde_json::{Value, json};

const HORIZON: i64 = 440_000;

fn roots() -> (PathBuf, PathBuf) {
    let get = |k: &str| PathBuf::from(env::var_os(k).unwrap_or_else(|| panic!("{k} must be set")));
    (get("HFMODEM_S1_FIXTURES"), get("HFMODEM_S1_DATA"))
}

/// The IRS S1b episode with this fault script, or the clean one, and its ID,
/// found by manifest alone: the runner opens and checks the one it runs.
fn irs(fixtures: &Path, fault: Option<&str>) -> (PathBuf, String) {
    for e in fs::read_dir(fixtures).unwrap() {
        let dir = e.unwrap().path();
        let Ok(bytes) = fs::read(dir.join("manifest.json")) else {
            continue;
        };
        let m: Value = serde_json::from_slice(&bytes).unwrap();
        let irs = m["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["name"] == "irs.wav");
        if m["kind"] == "s1b" && irs && m["fault_script"]["name"].as_str() == fault {
            let id = to_hex(&hfmodem_s1::digest::sha256(&bytes));
            return (dir, id);
        }
    }
    panic!("no IRS S1b episode with fault {fault:?}");
}

fn campaign(dir: &Path, fixture_ids: &[&str]) -> PathBuf {
    let seed = hfmodem_s1::digest::sha256(b"b7 smoke");
    let order: Vec<Value> = fixture_ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            json!({"ordinal": i, "fixture_id": id, "recording": false,
                "session_id": campaign::session_id(&seed, i as u32).to_string(),
                "initial_connect_gen": 0, "tape_start": 0, "horizon_sample": HORIZON})
        })
        .collect();
    let mut c = json!({"schema_version": 2, "seed": to_hex(&seed),
        "session_derivation": campaign::SESSION_DERIVATION,
        "unit_policy_id": "fixed-kind-k-v2", "evidence_class": "development",
        "accelerated": false, "coverage": "smoke", "order": order});
    c["campaign_id"] = json!(to_hex(&campaign::id_of(&c).unwrap()));
    let path = dir.join("campaign.json");
    fs::write(&path, serde_json::to_vec(&c).unwrap()).unwrap();
    path
}

fn runner(fixture: &Path, data: &Path, campaign: &Path, out: &Path, extra: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_hfmodem-s1b"));
    for cap in hfmodem_s1::harness::CAPS {
        c.env(cap, "1");
    }
    c.arg("--fixture")
        .arg(fixture)
        .arg("--data")
        .arg(data)
        .arg("--campaign")
        .arg(campaign)
        .arg("--out")
        .arg(out)
        .args(extra)
        .output()
        .unwrap()
}

fn receipt(out: &Path) -> Value {
    serde_json::from_slice(&fs::read(out.join("receipt.json")).unwrap()).unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let d = env::temp_dir().join(format!("hfmodem-s1b-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn check_episode(e: &Value) {
    assert!(e["verdicts"].as_u64().unwrap() > 0, "{e}");
    assert_eq!(e["sets"]["published"], e["sets"]["planned"], "{e}");
    assert!(e["sets"]["planned"].as_u64().unwrap() > 0, "{e}");
    assert_eq!(e["sets"]["matched"], e["sets"]["drained"], "{e}");
    assert_eq!(e["trace"]["dropped"], 0);
    assert_eq!(e["capture"]["refused"], 0);
    let threads = e["threads"].as_object().unwrap();
    assert_eq!(threads.len(), 3);
    for t in threads.values() {
        assert_eq!(t["policy"], "other", "{t}");
    }
}

#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn a_paced_smoke_decides_as_the_unpaced_pass_and_publishes_every_set() {
    let (fixtures, data) = roots();
    let tmp = scratch("smoke");
    let (clean, clean_id) = irs(&fixtures, None);
    let c = campaign(&tmp, &[&clean_id]);
    let out = tmp.join("clean");
    let o = runner(&clean, &data, &c, &out, &["--diagnostic"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r = receipt(&out);
    assert_eq!(r["results"]["semantic"], "passed");
    assert_eq!(r["run"]["timing_evidence"], false);
    assert_eq!(r["run"]["cpu2_tie_break"], "release");
    let e = &r["results"]["episodes"][0];
    check_episode(e);
    assert_eq!(e["compared"], e["verdicts"]);
    assert_eq!(e["mismatches"], json!([]));
    for (name, s) in r["streams"].as_object().unwrap() {
        let bytes = fs::read(out.join(name)).unwrap();
        assert_eq!(s["bytes"], bytes.len(), "{name}");
    }
    let _ = fs::remove_dir_all(&tmp);
}

/// A fault case under the other tie-break: its episode receipt and ready sets.
fn fault_smoke(script: &str) -> (Value, String) {
    let (fixtures, data) = roots();
    let tmp = scratch(script);
    let (dir, id) = irs(&fixtures, Some(script));
    let c = campaign(&tmp, &[&id]);
    let out = tmp.join("out");
    let args = ["--diagnostic", "--tie-break", "ready-fifo"];
    let o = runner(&dir, &data, &c, &out, &args);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r = receipt(&out);
    assert_eq!(r["run"]["cpu2_tie_break"], "ready-fifo");
    let e = r["results"]["episodes"][0].clone();
    check_episode(&e);
    let sets = fs::read_to_string(out.join("ready_sets.jsonl")).unwrap();
    let _ = fs::remove_dir_all(&tmp);
    (e, sets)
}

#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn a_lost_block_is_paced_as_a_known_gap_and_read_as_missing_support() {
    let (_, sets) = fault_smoke("gap-first-row-v1.jsonl");
    assert!(sets.contains("\"reason\":\"incomplete_support\""), "{sets}");
}

#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn a_held_block_holds_the_blocks_behind_it_to_its_own_delivery() {
    let (e, _) = fault_smoke("late-first-row-v1.jsonl");
    // They share its due instant, so one wake delivers them together.
    assert!(e["capture"]["most_at_once"].as_u64().unwrap() > 1, "{e}");
}

#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn a_timed_run_of_an_incomplete_episode_is_refused_before_timing() {
    let (fixtures, data) = roots();
    let tmp = scratch("refused");
    let (clean, id) = irs(&fixtures, None);
    let c = campaign(&tmp, &[&id]);
    let out = tmp.join("out");
    let o = runner(&clean, &data, &c, &out, &[]);
    assert_eq!(o.status.code(), Some(2));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("a healthy activation is blocked"), "{err}");
    assert!(!out.join("receipt.json").exists());
    let _ = fs::remove_dir_all(&tmp);
}

/// The clean IRS episode bootstrapped by `hfmodem-s1b bounds` and run
/// diagnostic with those bounds listed: every ready-set walk starts bounded
/// and never overruns (S1b design §8).
#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn a_bootstrapped_episode_s_ready_set_walks_start_bounded_and_never_overrun() {
    let (fixtures, data) = roots();
    let tmp = scratch("bootstrapped");
    let (clean, _) = irs(&fixtures, None);
    let boot = tmp.join("bootstrap");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_hfmodem-s1b"));
    for cap in hfmodem_s1::harness::CAPS {
        cmd.env(cap, "1");
    }
    let o = cmd
        .args(["bounds", "--repeat", "1", "--fixture"])
        .arg(&clean)
        .args(["--data"])
        .arg(&data)
        .arg("--out")
        .arg(&boot)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let (rows, bootstrap) = (
        fs::read(boot.join(bounds::BOUNDS_FILE)).unwrap(),
        fs::read(boot.join(bounds::RECEIPT_FILE)).unwrap(),
    );
    let f = fixture::open(&clean, &data).unwrap();
    let mut body = f.manifest.raw.clone();
    let m = body.as_object_mut().unwrap();
    m.remove("files");
    m["bounds_file"] = json!({"name": bounds::BOUNDS_FILE, "digest": to_hex(&sha256(&rows))});
    m["unknown"].as_object_mut().unwrap().remove("bounds_file");
    let mut files: Vec<(&str, Vec<u8>)> = f
        .files
        .iter()
        .map(|(n, b)| (n.as_str(), b.clone()))
        .collect();
    files.push((bounds::BOUNDS_FILE, rows));
    files.push((bounds::RECEIPT_FILE, bootstrap));
    let root = tmp.join("listed");
    fs::create_dir_all(&root).unwrap();
    fs::copy(
        fixtures.join("comparators.json"),
        root.join("comparators.json"),
    )
    .unwrap();
    let (dir, id) = fixture::write(&root, body, &files).unwrap();
    let c = campaign(&tmp, &[&to_hex(&id)]);
    let out = tmp.join("out");
    let o = runner(&dir, &data, &c, &out, &["--diagnostic"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r = receipt(&out);
    assert_eq!(r["run"]["bounds"]["missing"], json!([]));
    let e = &r["results"]["episodes"][0];
    check_episode(e);
    let walks = e["ready_set_walks"].as_array().unwrap();
    assert!(!walks.is_empty());
    for w in walks {
        for job in ["build", "publish"] {
            let walk = &w[job];
            assert!(walk["start"]["bounded"]["cpu_ns"].is_u64(), "{job}: {walk}");
            assert_eq!(walk["overrun_at_resume"], false, "{job}: {walk}");
            assert_eq!(walk["overrun_at_finish"], false, "{job}: {walk}");
        }
    }
    let _ = fs::remove_dir_all(&tmp);
}
