// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The bootstrap command (S1b design §8), in its own process, on each
//! generated S1b episode, then that episode's timed preflight with the
//! bounds listed.
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

use hfmodem_engine::p1::UnitPolicy;
use hfmodem_s1::{
    bounds::{self, Provenance},
    digest::{sha256, to_hex},
    fixture, harness,
};
use serde_json::{Value, json};

fn roots() -> (PathBuf, PathBuf) {
    let get = |k: &str| PathBuf::from(env::var_os(k).unwrap_or_else(|| panic!("{k} must be set")));
    (get("HFMODEM_S1_FIXTURES"), get("HFMODEM_S1_DATA"))
}

/// The bootstrap's flags are exact: an unknown or repeated flag, or one
/// without its value, is refused before anything is read.
#[test]
fn the_bootstrap_refuses_flags_it_does_not_know() {
    for (args, want) in [
        (
            &["--fixture", "f", "--bogus", "x"][..],
            "unknown argument --bogus",
        ),
        (
            &["--fixture", "f", "--fixture", "g"][..],
            "--fixture given twice",
        ),
        (
            &["--fixture", "f", "--repeat"][..],
            "--repeat needs a value",
        ),
        (&["--diagnostic"][..], "unknown argument --diagnostic"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_hfmodem-s1b"))
            .arg("bounds")
            .args(args)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(want), "{args:?}: {err}");
    }
}

/// `f` written under `root` with `rows` and `receipt` listed.
fn listed(
    f: &fixture::Fixture,
    rows: &[u8],
    receipt: &[u8],
    root: &Path,
    fixtures: &Path,
) -> PathBuf {
    let mut body = f.manifest.raw.clone();
    let o = body.as_object_mut().unwrap();
    o.remove("files");
    o["bounds_file"] = json!({"name": bounds::BOUNDS_FILE, "digest": to_hex(&sha256(rows))});
    o["unknown"].as_object_mut().unwrap().remove("bounds_file");
    let mut files: Vec<(&str, Vec<u8>)> = f
        .files
        .iter()
        .map(|(n, b)| (n.as_str(), b.clone()))
        .collect();
    files.push((bounds::BOUNDS_FILE, rows.to_vec()));
    files.push((bounds::RECEIPT_FILE, receipt.to_vec()));
    fs::create_dir_all(root).unwrap();
    fs::copy(
        fixtures.join("comparators.json"),
        root.join("comparators.json"),
    )
    .unwrap();
    fixture::write(root, body, &files).unwrap().0
}

/// Every clean episode's bootstrap measures its reads and, where it builds
/// a set, both ready-set jobs at their structural units in 2 × repeat × B
/// trials, a swept one at least each pass; its timed preflight then admits
/// every bound. A fault case has no bootstrap, and its timed preflight is
/// incomplete.
#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn generated_episodes_admit_their_own_bootstrap_bounds() {
    let (root, data) = roots();
    let temp = env::temp_dir().join(format!("hfmodem-s1b-bounds-{}", std::process::id()));
    let (mut clean, mut faults, mut with_sets) = (0, 0, 0);
    let mut dirs: Vec<_> = fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        let f = fixture::open(&dir, &data).unwrap();
        let Some(s) = f.s1b.as_ref() else { continue };
        let class = bounds::input_class(&f).unwrap();
        let reads = harness::config(&f, 0, 0, false, Some(UnitPolicy::FIXED_KIND_K_V2));
        let registry = sha256(&fs::read(root.join("comparators.json")).unwrap());
        let expect = Provenance::here(&reads, registry, class.clone());
        let out = temp.join(to_hex(&f.id));
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_hfmodem-s1b"));
        cmd.args(["bounds", "--repeat", "1", "--fixture"])
            .arg(&dir)
            .arg("--data")
            .arg(&data)
            .arg("--out")
            .arg(&out);
        for cap in harness::CAPS {
            cmd.env(cap, "1");
        }
        let run = cmd.output().unwrap();
        let needs = bounds::needs(&f);
        if s.fault_script.is_some() {
            assert!(!run.status.success());
            assert!(String::from_utf8_lossy(&run.stderr).contains("fault case"));
            match bounds::preflight(&f, &expect, bounds::Run::Timed) {
                Err(bounds::Refusal::Incomplete(m)) => assert_eq!(m.len(), 1 + needs.len()),
                other => panic!("{class}: {other:?}"),
            }
            faults += 1;
            continue;
        }
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let receipt = fs::read(out.join(bounds::RECEIPT_FILE)).unwrap();
        let rows = fs::read(out.join(bounds::BOUNDS_FILE)).unwrap();
        let read = bounds::read(&rows, &receipt, &expect).unwrap();
        assert_eq!(read.len(), needs.len(), "{class}: a bound for each need");
        assert!(read.iter().all(|b| b.max_remaining_units > 0 && !b.target));
        let sets = bounds::sets(&f) as u64;
        let v: Value = serde_json::from_slice(&receipt).unwrap();
        assert_eq!(v["ready_sets"]["sets_per_pass"], sets);
        if sets > 0 {
            for job in ["ready_set_build", "ready_set_publish"] {
                let step = &v["steps"][job];
                assert_eq!(step["jobs"], 2 * sets, "{class}: {job}");
                assert!(step["cold"].as_u64().unwrap() >= 2, "{class}: {job}");
                assert!(step["polls_max"].as_u64().unwrap() <= 8);
            }
            with_sets += 1;
        }

        let dir = listed(&f, &rows, &receipt, &temp.join("listed"), &root);
        let e = fixture::open(&dir, &data).unwrap();
        assert_eq!(bounds::input_class(&e).unwrap(), class);
        let frozen = bounds::preflight(&e, &expect, bounds::Run::Timed).unwrap();
        assert!(frozen.missing.is_empty(), "{class}: {:?}", frozen.missing);
        clean += 1;
    }
    fs::remove_dir_all(&temp).ok();
    assert!(
        clean >= 3 && faults >= 2 && with_sets >= 1,
        "{clean} clean episodes ({with_sets} with sets), {faults} fault cases"
    );
}
