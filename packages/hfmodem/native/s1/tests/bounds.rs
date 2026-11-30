// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Bootstrap bounds (S1b design §3.2, B4a): their derivation from a
//! receipt, and the reader's refusal of any that do not bind to the run.
mod common;
#[path = "../src/source_identity.rs"]
mod source_identity;

use std::{fs, path::Path, process::Command};

use common::Temp;
use hfmodem_engine::{
    boundary::RxKind,
    p1::{Arithmetic, Tones, UnitPolicy},
};
use hfmodem_s1::{
    bounds::{self, Bootstrap, Measured, Provenance, Reads, ReadyMeasured},
    digest::{sha256, to_hex},
    fixture, provenance,
};
use serde_json::{Value, json};

fn measured(polls_max: u64, step_cpu_max_ns: u64, step_polls_max: u64) -> Measured {
    Measured {
        reads: 2,
        polls_max,
        steps: 10,
        step_cpu_max_ns,
        step_polls_max,
    }
}

fn ready(units_max: u64, step_cpu_max_ns: u64) -> ReadyMeasured {
    ReadyMeasured {
        jobs: 4,
        units_max,
        steps: 20,
        step_cpu_max_ns,
        step_polls_max: 8,
        cold: 2,
    }
}

/// A receipt from another run of this build: control and packet reads,
/// neither a whole number of steps at k.
fn bootstrap() -> Bootstrap {
    let mut kinds = [Measured::default(); RxKind::ALL.len()];
    kinds[RxKind::Control as usize] = measured(40, 100_000, 25);
    kinds[RxKind::Packet as usize] = measured(300, 400_000, 16);
    Bootstrap {
        provenance: Provenance {
            build_id: Some(sha256(b"build")),
            policy_id: "fixed-kind-k-v2".into(),
            reads: Reads {
                trials: false,
                tones: Tones::Stream,
                arithmetic: Arithmetic::Scalar,
                history_samples: 1 << 20,
                hann_cache_blocks: 4096,
                comparators: sha256(b"comparators.json"),
            },
            input_class: "tape:0123".into(),
            platform_id: "macos/arm64/test".into(),
            host_id: Some("bench".into()),
        },
        run_id: "another run".into(),
        fixture: sha256(b"fixture"),
        policy: UnitPolicy::FIXED_KIND_K_V2,
        repeat: 1,
        dispatch_ns: (1_100, 13_500),
        kinds,
        sets: 2,
        ready: Some([ready(33, 3_000), ready(34, 4_000)]),
        build: json!({}),
        platform: json!({}),
    }
}

fn files(b: &Bootstrap) -> (Vec<u8>, Vec<u8>) {
    let receipt = b.receipt();
    (bounds::encode(&bounds::derive(&receipt).unwrap()), receipt)
}

#[test]
fn a_bound_is_the_steps_of_the_largest_read_s_polls_times_the_largest_step_plus_dispatch() {
    let receipt = bootstrap().receipt();
    let rows = bounds::derive(&receipt).unwrap();
    let kinds: Vec<_> = rows.iter().map(|r| r["kind"].as_str()).collect();
    assert_eq!(kinds, [Some("packet"), Some("control"), None, None]);
    let control = &rows[1];
    assert_eq!(control["id"], 1);
    assert_eq!(control["phase"], "start");
    assert_eq!(control["max_remaining_units"], 40);
    assert_eq!(control["k"], 25);
    assert_eq!(control["k_step_cpu_max_ns"], 100_000);
    // 40 polls at k = 25 are one whole step and the partial one that ends the read.
    assert_eq!(control["remaining_cpu_ns"], 2 * 100_000);
    // Dispatch is the measured maximum, not its p99.9.
    assert_eq!(control["dispatch_per_step_ns"], 13_500);
    assert_eq!(control["dispatch_ns"], 2 * 13_500);
    assert_eq!(control["interference_ns"], Value::Null);
    assert!(control["unknown"]["interference_ns"].is_string());
    assert_eq!(control["evidence_class"], "development");
    assert_eq!(control["status"], "passed");
    assert_eq!(control["bootstrap_receipt"], to_hex(&sha256(&receipt)));
    let v: Value = serde_json::from_slice(&receipt).unwrap();
    let inventory = serde_json::to_string(&v["remaining_inventory"]).unwrap();
    assert_eq!(
        control["inventory_digest"],
        to_hex(&sha256(inventory.as_bytes()))
    );
    for job in ["ready_set_build", "ready_set_publish"] {
        assert!(v["unmeasured"].get(job).is_none(), "{job}");
    }
}

#[test]
fn the_rows_follow_from_the_receipt_and_parse_as_s1b_bounds() {
    let b = bootstrap();
    let (rows, receipt) = files(&b);
    let read = bounds::read(&rows, &receipt, &b.provenance).unwrap();
    assert_eq!(read.len(), 4);
    assert_eq!(read[0].kind, Some(RxKind::Packet));
    // 300 polls at k = 16: 18 whole steps and a partial one.
    assert_eq!(read[0].k, 16);
    assert_eq!(read[0].remaining_cpu_ns, Some(19 * 400_000));
    assert_eq!(read[0].dispatch_ns, Some(19 * 13_500));
    assert_eq!(read[0].k_step_cpu_max_ns, Some(400_000));
    assert!(!read[0].target);
}

#[test]
fn a_step_past_k_or_an_overflowing_bound_derives_nothing() {
    let mut b = bootstrap();
    b.kinds[RxKind::Control as usize].step_polls_max = 26;
    let e = bounds::derive(&b.receipt()).unwrap_err();
    assert!(e.contains("polled past k = 25"), "{e}");
    let mut b = bootstrap();
    b.kinds[RxKind::Packet as usize].polls_max = u64::MAX / 2;
    let e = bounds::derive(&b.receipt()).unwrap_err();
    assert!(e.contains("overflows"), "{e}");
}

#[test]
fn bounds_of_another_build_policy_read_setting_input_class_platform_or_host_are_refused() {
    let b = bootstrap();
    let (rows, receipt) = files(&b);
    let edits: [(&str, fn(&mut Provenance)); 11] = [
        ("build_id", |p| p.build_id = Some(sha256(b"other build"))),
        ("policy_id", |p| p.policy_id = "fixed-kind-k-v1".into()),
        ("trials", |p| p.reads.trials = true),
        ("tones", |p| p.reads.tones = Tones::Request),
        ("arithmetic", |p| p.reads.arithmetic = Arithmetic::Neon),
        ("history_samples", |p| p.reads.history_samples /= 2),
        ("hann_cache_blocks", |p| p.reads.hann_cache_blocks /= 2),
        ("comparators", |p| {
            p.reads.comparators = sha256(b"another registry")
        }),
        ("input_class", |p| p.input_class = "tape:4567".into()),
        ("platform_id", |p| {
            p.platform_id = "linux/aarch64/test".into()
        }),
        ("host_id", |p| p.host_id = Some("elsewhere".into())),
    ];
    for (field, edit) in edits {
        let mut expect = b.provenance.clone();
        edit(&mut expect);
        let e = bounds::read(&rows, &receipt, &expect).unwrap_err();
        assert!(
            e.contains(&format!("bounds are for {field}")),
            "{field}: {e}"
        );
    }
}

#[test]
fn a_line_that_does_not_follow_from_its_receipt_is_refused() {
    let b = bootstrap();
    let (rows, receipt) = files(&b);
    let text = String::from_utf8(rows.clone()).unwrap();
    let mut lines: Vec<&str> = text.lines().collect();
    // Consistent arithmetic, but not what the receipt measured.
    let halved = lines[1]
        .replace(
            "\"k_step_cpu_max_ns\":100000",
            "\"k_step_cpu_max_ns\":50000",
        )
        .replace("\"remaining_cpu_ns\":200000", "\"remaining_cpu_ns\":100000");
    lines[1] = &halved;
    let edited = lines.join("\n") + "\n";
    let e = bounds::read(edited.as_bytes(), &receipt, &b.provenance).unwrap_err();
    assert!(e.contains("bound line 1"), "{e}");
    let first = text.lines().next().unwrap().to_owned() + "\n";
    let e = bounds::read(first.as_bytes(), &receipt, &b.provenance).unwrap_err();
    assert!(e.contains("bound line 1"), "{e}");

    let mut other = bootstrap();
    other.repeat = 2;
    let e = bounds::read(&rows, &other.receipt(), &b.provenance).unwrap_err();
    assert!(
        e.contains("bound line 0"),
        "a receipt binds its rows by digest: {e}"
    );
}

#[test]
fn a_receipt_must_name_the_run_that_measured_it() {
    let mut b = bootstrap();
    b.run_id = String::new();
    let (rows, receipt) = files(&b);
    let e = bounds::read(&rows, &receipt, &b.provenance).unwrap_err();
    assert!(e.contains("names no run"), "{e}");
}

#[test]
fn a_build_without_a_source_identity_binds_no_bounds() {
    let mut b = bootstrap();
    b.provenance.build_id = None;
    let e = bounds::derive(&b.receipt()).unwrap_err();
    assert!(e.contains("no source identity"), "{e}");
    let b = bootstrap();
    let (rows, receipt) = files(&b);
    let mut expect = b.provenance.clone();
    expect.build_id = None;
    let e = bounds::read(&rows, &receipt, &expect).unwrap_err();
    assert!(e.contains("unknown build identity"), "{e}");
}

#[test]
fn a_host_without_a_machine_identity_binds_no_bounds() {
    let mut b = bootstrap();
    b.provenance.host_id = None;
    let e = bounds::derive(&b.receipt()).unwrap_err();
    assert!(e.contains("no machine identity"), "{e}");
    let b = bootstrap();
    let (rows, receipt) = files(&b);
    let mut expect = b.provenance.clone();
    expect.host_id = None;
    let e = bounds::read(&rows, &receipt, &expect).unwrap_err();
    assert!(e.contains("unknown host identity"), "{e}");
}

/// The machine's identity, never its nodename, which macOS renames.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn this_host_has_a_stable_machine_identity() {
    let id = provenance::host_id().expect("a machine identity");
    assert_eq!(id.len(), 64);
    assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_ne!(id, hfmodem_s1::meter::host());
    assert_eq!(provenance::host_id(), Some(id));
}

/// This checkout's build script found its source.
#[test]
fn this_build_has_a_source_identity() {
    assert!(provenance::build_id().is_some());
    assert_eq!(
        provenance::build()["source_identity"]
            .as_str()
            .map(str::len),
        Some(40)
    );
}

fn git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The identity follows the source under `native` and nothing else.
#[test]
fn the_source_identity_is_the_native_tree_alone() {
    let temp = Temp::new();
    let repo = temp.0.join("repo");
    let native = repo.join("packages/hfmodem/native");
    let scratch = temp.0.join("scratch");
    fs::create_dir_all(native.join("engine")).unwrap();
    fs::create_dir_all(repo.join("working")).unwrap();
    fs::create_dir_all(&scratch).unwrap();
    fs::write(native.join("engine/lib.rs"), "pub fn f() {}\n").unwrap();
    fs::write(repo.join("working/notes.md"), "notes\n").unwrap();
    git(&repo, &["init", "-q"]);
    git(&repo, &["add", "."]);
    git(&repo, &["commit", "-q", "-m", "one"]);
    let id = || source_identity::of(&native, &scratch).unwrap();
    let clean = id();
    assert!(!clean.dirty);
    assert!(clean.inputs.contains(&native.join("engine/lib.rs")));

    fs::write(repo.join("working/notes.md"), "more notes\n").unwrap();
    assert_eq!(id().identity, clean.identity, "an edit outside native");
    git(&repo, &["commit", "-q", "-am", "two"]);
    let committed = id();
    assert_eq!(
        committed.identity, clean.identity,
        "a commit outside native"
    );
    assert_ne!(committed.revision, clean.revision);

    fs::write(native.join("engine/lib.rs"), "pub fn g() {}\n").unwrap();
    let edited = id();
    assert!(edited.dirty);
    assert_ne!(
        edited.identity, clean.identity,
        "an uncommitted native edit"
    );
    git(&repo, &["checkout", "-q", "--", "."]);
    assert_eq!(id().identity, clean.identity);

    fs::write(native.join("engine/new.rs"), "pub fn h() {}\n").unwrap();
    assert_ne!(id().identity, clean.identity, "an untracked native file");
    fs::remove_file(native.join("engine/new.rs")).unwrap();

    let outside = temp.0.join("outside");
    assert!(source_identity::of(&outside, &scratch).is_none());
}

#[test]
fn bounds_this_run_measured_never_bound_it() {
    let mut b = bootstrap();
    b.run_id = bounds::run_id().into();
    let (rows, receipt) = files(&b);
    let e = bounds::read(&rows, &receipt, &b.provenance).unwrap_err();
    assert!(e.contains("this run measured these bounds"), "{e}");
}

#[test]
fn only_development_receipts_of_the_named_policy_derive() {
    let receipt = bootstrap().receipt();
    let mut v: Value = serde_json::from_slice(&receipt).unwrap();
    v["evidence_class"] = json!("target");
    let e = bounds::derive(&serde_json::to_vec(&v).unwrap()).unwrap_err();
    assert!(e.contains("development"), "{e}");
    let mut v: Value = serde_json::from_slice(&receipt).unwrap();
    v["unit_policy"]["units_per_step"]["control"] = json!(24);
    let e = bounds::derive(&serde_json::to_vec(&v).unwrap()).unwrap_err();
    assert!(e.contains("units_per_step"), "{e}");
}

/// Each ready-set job is bounded at its structural units, a full set's,
/// at k = 8: five steps of its largest step, plus five dispatches.
#[test]
fn a_ready_set_bound_is_five_structural_steps_of_its_largest_step_plus_dispatch() {
    let receipt = bootstrap().receipt();
    let rows = bounds::derive(&receipt).unwrap();
    for (row, job, units, step) in [
        (&rows[2], "ready_set_build", 33, 3_000),
        (&rows[3], "ready_set_publish", 34, 4_000),
    ] {
        assert_eq!(row["job_kind"], job);
        assert_eq!(row["kind"], Value::Null);
        assert_eq!(row["phase"], "start");
        assert_eq!(row["max_remaining_units"], units);
        assert_eq!(row["k"], 8);
        assert_eq!(row["k_step_cpu_max_ns"], step);
        assert_eq!(row["remaining_cpu_ns"], 5 * step);
        assert_eq!(row["dispatch_ns"], 5 * 13_500);
    }
    let v: Value = serde_json::from_slice(&receipt).unwrap();
    assert_eq!(v["steps"]["ready_set_build"]["jobs"], 4);
    assert_eq!(v["steps"]["ready_set_publish"]["cold"], 2);
    assert_eq!(v["ready_sets"]["sets_per_pass"], 2);
}

/// Every row names both dispatch terms provisional, as `interference_ns`
/// unknown: S1's charge until S1b measures its own.
#[test]
fn every_bound_row_carries_the_provisional_dispatch_reasons() {
    for row in bounds::derive(&bootstrap().receipt()).unwrap() {
        for field in ["dispatch_ns", "dispatch_per_step_ns"] {
            assert!(row[field].is_u64(), "{field}");
            assert_eq!(row["unknown"][field], bounds::DISPATCH);
        }
        assert!(row["unknown"]["interference_ns"].is_string());
    }
}

/// Only the two dispatch terms may carry a reason beside a value; every
/// null still needs one.
#[test]
fn only_a_dispatch_term_may_carry_a_reason_beside_its_value() {
    let (rows, _) = files(&bootstrap());
    let line = String::from_utf8(rows)
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_owned();
    let parse = |v: &Value| {
        fixture::s1b::decode_bounds(
            (fixture::canonical(v).unwrap() + "\n").as_bytes(),
            bounds::BOUNDS_FILE,
        )
    };
    let v: Value = serde_json::from_str(&line).unwrap();
    assert!(parse(&v).is_ok());
    for field in [
        "k_step_cpu_max_ns",
        "remaining_cpu_ns",
        "max_remaining_units",
    ] {
        let mut w = v.clone();
        w["bound"]["unknown"][field] = json!("a reason beside a value");
        let e = format!("{:?}", parse(&w).unwrap_err());
        assert!(e.contains("only a dispatch term"), "{field}: {e}");
    }
    let mut w = v.clone();
    w["bound"]["unknown"]
        .as_object_mut()
        .unwrap()
        .remove("interference_ns");
    assert!(parse(&w).is_err(), "a null without its reason");
    let mut w = v.clone();
    for field in ["dispatch_ns", "dispatch_per_step_ns"] {
        w["bound"]["unknown"].as_object_mut().unwrap().remove(field);
    }
    assert!(
        parse(&w).is_ok(),
        "a dispatch term's reason is allowed, not owed"
    );
}

/// The derivation refuses a ready-set row out of structure.
#[test]
fn a_ready_set_row_out_of_structure_derives_nothing() {
    let receipt: Value = serde_json::from_slice(&bootstrap().receipt()).unwrap();
    let derive = |edit: &dyn Fn(&mut Value)| {
        let mut v = receipt.clone();
        edit(&mut v);
        bounds::derive(&serde_json::to_vec(&v).unwrap()).unwrap_err()
    };
    let cases: [(&str, &dyn Fn(&mut Value)); 7] = [
        ("has no kind", &|v| {
            v["remaining_inventory"][2]["kind"] = json!("control")
        }),
        ("measures starts", &|v| {
            v["remaining_inventory"][2]["phase"] = json!("resume")
        }),
        ("inventoried twice", &|v| {
            let dup = v["remaining_inventory"][3].clone();
            v["remaining_inventory"].as_array_mut().unwrap().push(dup);
        }),
        ("not the structural 33", &|v| {
            v["remaining_inventory"][2]["max_remaining_units"] = json!(32)
        }),
        ("another k", &|v| {
            v["steps"]["ready_set_publish"]["k"] = json!(16)
        }),
        ("polled past k = 8", &|v| {
            v["steps"]["ready_set_build"]["polls_max"] = json!(9)
        }),
        ("both ready-set jobs or neither", &|v| {
            v["remaining_inventory"].as_array_mut().unwrap().pop();
        }),
    ];
    for (want, edit) in cases {
        let e = derive(edit);
        assert!(e.contains(want), "{want}: {e}");
    }
}

/// A receipt with no trials, or an episode with no sets, lists the jobs as
/// unmeasured with its reason and derives no row for them.
#[test]
fn ready_set_jobs_without_trials_or_sets_are_named_unmeasured() {
    for (sets, ready, why) in [
        (2, None, "no ready-set trials ran"),
        (0, bootstrap().ready, "the episode builds no ready set"),
    ] {
        let mut b = bootstrap();
        (b.sets, b.ready) = (sets, ready);
        let receipt = b.receipt();
        let v: Value = serde_json::from_slice(&receipt).unwrap();
        assert_eq!(v["unmeasured"]["ready_set_build"], why);
        assert_eq!(v["unmeasured"]["ready_set_publish"], why);
        assert_eq!(bounds::derive(&receipt).unwrap().len(), 2);
    }
}
