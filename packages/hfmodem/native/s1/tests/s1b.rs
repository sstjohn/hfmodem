// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The version-2 S1b reader (S1b schemas §4.1–4.2): one small valid fixture,
//! and one refusal per check, each a single edit of it.
#![recursion_limit = "256"]
mod common;
use common::*;
use hfmodem_engine::boundary::*;
use hfmodem_s1::{
    bounds,
    digest::{sha256, to_hex},
    fixture::{s1b::Selected, *},
    harness,
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const HORIZON: i64 = 200_000;

fn ns(sample: i64) -> i64 {
    sample * 1_000_000_000 / 48_000
}

fn hex(b: &[u8]) -> String {
    to_hex(&sha256(b))
}

fn bytes(pcm: &[f32]) -> Vec<u8> {
    pcm.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn opp(raster_index: i64) -> Value {
    json!({"session_id": format!("{:032x}", 7u128), "grid_epoch": 0,
           "raster_index": raster_index, "subslot": 0, "direction": 0})
}

fn request() -> Value {
    json!({"connect_gen": 1, "ordinal": 0})
}

fn script() -> Vec<u8> {
    let id = RequestId::new(1, 0);
    let ops = [
        (
            0,
            Op::Reset {
                connect_gen: 1,
                start: 0,
            },
        ),
        (128, Op::Block { frames: 128 }),
        (
            128,
            Op::Request(RxRequest {
                id,
                support: range(0, 128),
                valid: range(0, 128),
                release_sample: 128,
                cutoff_sample: 60_000,
                common: Common {
                    duration_s: 0.24,
                    acquire_hop_s: 0.01,
                    acquire_span_s: 0.5,
                    frequencies: [Rational::integer(1400), Rational::integer(1600)],
                },
                params: RxParams::Control { at_s: 0.0 },
            }),
        ),
        (128, Op::Commit(id)),
        (128, Op::Eof { final_sample: 128 }),
    ];
    let lines: Vec<_> = ops
        .into_iter()
        .enumerate()
        .map(|(seq, (at_sample, op))| ScriptLine {
            seq: seq as u64,
            at_sample,
            op,
        })
        .collect();
    encode_script(&lines).unwrap()
}

fn geometry(id: u32, d: i64, frames: i64, longest: i64) -> Value {
    json!({"geometry": {"id": id, "capture_clock": 0, "output_clock": 0, "A_sample": d, "D_sample": d,
        "K_offset_ns": ns(d) - 40_000_000, "Q_offset_ns": ns(d) - 5_000_000,
        "S_offset_ns": ns(d) - 7_000_000, "U_offset_ns": ns(d + frames),
        "C_offset_ns": ns(d + longest), "sample_range": [d, d + longest],
        "key_lead_ns": 10_000_000, "calibration_id": 0, "uncertainty_ns": 0}})
}

fn opportunity(raster: i64, class: &str, extra: Value) -> Value {
    let mut o = json!({"opportunity_id": opp(raster), "role": "irs", "regime": "clean",
        "epoch": {"session_id": format!("{:032x}", 7u128), "config_gen": 1, "authority_gen": 1,
                  "connect_gen": 1, "grid_epoch": 0, "capture_epochs": {"loss": 0, "mapping": 0},
                  "output_epochs": {"loss": 0, "mapping": 0}},
        "classification": class, "classified_at_sample": 128, "reference_reason": "test",
        "provenance_id": 0, "cause_evidence": [0], "path_id": 0, "geometry_id": null,
        "support_cutoff": null, "default_capsule": null, "required_requests": [],
        "completion_class": "none", "prerequisite_ids": [],
        "expected_outcome": if class == "protocol_owed" { "hit" } else { "not_owed" },
        "useful_decode_expected": "default"});
    for (k, v) in extra.as_object().unwrap() {
        o[k] = v.clone();
    }
    json!({"opportunity": o})
}

struct Case {
    script: Vec<u8>,
    body: Value,
    plans: Vec<Value>,
    ledger: Vec<Value>,
    events: Vec<Value>,
    pcm: Vec<Vec<f32>>,
    extra: Vec<(&'static str, Vec<u8>)>,
    drop: Vec<&'static str>,
    keep_ledger_digest: bool,
    checked: Option<Checked>,
}

/// Receipts for the decode and label checks, which `write_to` binds to the
/// plans and events it writes.
struct Checked {
    /// `(pcm, claim, decoded)` for each waveform the plans name.
    decodes: Vec<(Vec<f32>, Value, Value)>,
    pcm_status: &'static str,
    labels_ok: bool,
}

fn control(index: u8, invert: bool) -> Value {
    json!({"kind": "control", "index": index, "invert": invert})
}

impl Case {
    fn valid() -> Self {
        let (row, default) = (vec![0.5f32, -0.5, 0.25, 0.0], vec![0.125f32, 0.0, -0.125]);
        let (rw, dw) = (hex(&bytes(&row)), hex(&bytes(&default)));
        let decision = hex(b"decision");
        let capsule = |raster: i64, id: u64, longest: u32| {
            json!({"capsule": {"opportunity_id": opp(raster), "path_id": 0, "capsule":
                {"capsule_id": id, "waveform": dw, "frames": 3, "max_key_samples": longest}}})
        };
        let plans = vec![
            json!({"row": {"plan_id": 0, "opportunity_id": opp(1), "path_id": 0, "predicate": 0,
                "required_request": request(), "required_decision": decision, "waveform": rw,
                "frames": 4, "transition_id": 0, "credit_delta": 0, "next_default": 2}}),
            capsule(1, 1, 4),
            capsule(2, 2, 3),
            json!({"binding": {"opportunity_id": opp(1), "path_id": 0, "row_order": [0],
                "default_capsule": 1, "required_control_seq": 0, "provenance_id": 0}}),
            json!({"binding": {"opportunity_id": opp(2), "path_id": 0, "row_order": [],
                "default_capsule": 2, "required_control_seq": 3, "provenance_id": 0}}),
            json!({"edge": {"opportunity_id": opp(1), "path_id": 0, "selected": {"row": 0},
                "transition_id": 0, "next_path_id": 0, "next_opportunity_id": opp(2),
                "next_default": 2, "obligation_end_id": null, "credit_delta": 0, "provenance_id": 0}}),
            json!({"edge": {"opportunity_id": opp(2), "path_id": 0, "selected": {"capsule": 2},
                "transition_id": 1, "next_path_id": 0, "next_opportunity_id": null,
                "next_default": null, "obligation_end_id": 1, "credit_delta": 0, "provenance_id": 0}}),
        ];
        let records = vec![
            json!({"provenance": {"id": 0, "source_path": "packages/hfmodem/hfmodem/shrike/onair.py",
                "source_revision": "sha256:test", "source_hash": hex(b"onair"), "line": 1,
                "reference_symbol": "RadioTx._tx", "independent_evidence_ids": []}}),
            geometry(0, 60_000, 3, 4),
            opportunity(
                1,
                "protocol_owed",
                json!({"geometry_id": 0, "default_capsule": 1,
                "support_cutoff": 60_000, "required_requests": [request()],
                "completion_class": "cs", "prerequisite_ids": [0], "useful_decode_expected": "fresh"}),
            ),
            geometry(1, 120_000, 3, 3),
            opportunity(
                2,
                "protocol_owed",
                json!({"geometry_id": 1, "default_capsule": 2}),
            ),
            json!({"obligation_end": {"end_id": 1, "cause": "disconnect", "effective_sample": 150_000,
                "last_owed_id": opp(2), "authority_gen": 1, "intent_id": null,
                "terminal_receipt_id": null, "provenance_id": 0}}),
            opportunity(3, "ended", json!({"useful_decode_expected": "none"})),
        ];
        let sample_map = || {
            json!({"clock": 0, "epochs": {"loss": 0, "mapping": 0}, "origin_sample": 0,
                "origin_ns": 0, "rate": [48000, 1], "rate_interval": [0, HORIZON],
                "uncertainty_ns": 0, "quality": "qualified", "valid": [0, HORIZON],
                "calibration_id": 0})
        };
        let mut unknown = json!({
            "bounds_file": "no bootstrap bounds",
            "reserves_file": "no reserve rows",
            "allocation_inventory_file.name": "pending",
            "allocation_inventory_file.digest": "pending",
            "unit_policy.dispatch_calibration_id": "none",
            "opportunity_counts.q": "unchecked",
            "completion_envelopes[*].evidence_id": "no paced trace",
        });
        let mut capacities = json!({"requests": 1, "outputs": 64, "plan_rows": 32,
            "key_plan_slots": 4, "prepared_window_slots": 4, "raw_history_samples": 128,
            "tone_history_samples": 128, "history_samples": 4096, "waveform_bytes": 28,
            "events": 1});
        for k in [
            "ready_set_slots",
            "state_slots",
            "driver_scratch_bytes",
            "rebuild_core_bytes",
            "step_histogram_bins",
            "worst_traces",
            "audit_bytes",
            "tap_bytes",
            "leases",
            "drops",
        ] {
            capacities[k] = Value::Null;
            unknown[format!("capacities.{k}")] = json!("runner");
        }
        let mut checks = json!({});
        for k in s1b::CHECKS {
            checks[k] = json!({"status": "incomplete", "input_hash": null, "receipt_hash": null});
            unknown[format!("independent_checks.{k}.input_hash")] = json!("none");
            unknown[format!("independent_checks.{k}.receipt_hash")] = json!("none");
        }
        let digest = hex(b"reference");
        let body = json!({
            "schema_version": 2, "kind": "s1b", "pipeline": "s1b", "data": [],
            "capture": {"stream": "tape.wav"},
            "comparators": {"digest": hex(b"{}")},
            "session_id": format!("{:032x}", 7u128), "config_gen": 1, "authority_gen": 1,
            "grid_epoch": 0,
            "limits": {"history_samples": 4096, "tone_history_samples": 4096, "hann_cache_blocks": 4},
            "horizon_sample": HORIZON,
            "reference": {"source_revision": "frozen", "normalized_ast_digest": digest,
                "rx_fingerprint": "rx-1", "argv": [], "forced_python_paths": []},
            "generator": {"path": "perf/s1_fixtures.py", "revision": "frozen", "digest": digest},
            "arithmetic_id": "p1-f32-scalar-h64-stream-v1",
            "clock_profile": {"rate": [48000, 1]}, "initial_state": {}, "r5_join": {},
            "r5_exact": false, "labels": {}, "unresolved": [],
            "pacing": {"rate": [48000, 1], "accelerated": false, "block_frames": 128},
            "clock_calibrations": [{"id": 0, "calibration_id": 0, "host_clock": 0,
                "capture_map": sample_map(), "output_map": sample_map(),
                "output_notice_ns": 5_000_000, "execution_margin_ns": 2_000_000,
                "uncertainty_basis": "declared fake calibration", "source_id": 0}],
            "unit_policy": {"id": "fixed-kind-k-v2", "units_per_step": {"rolling": 7, "packet": 16,
                "profile": 5, "control": 25, "timing": 42, "grid": 41, "acquire": 35},
                "inventory_digest": hex(b"inventory"), "dispatch_calibration_id": null,
                "timing_evidence": false},
            "bounds_file": null, "reserves_file": null, "fault_script": null,
            "allocation_inventory_file": {"name": null, "digest": null, "status": "pending"},
            "publication_allowance_ns": 1_000_000,
            "completion_envelopes": [{"request": request(), "terminal_frontier_bound": 128,
                "basis": "deadline plus a block", "evidence_id": null}],
            "output_lifetimes": [{"request": request(), "last_selection": opp(1),
                "release_deadline_sample": HORIZON, "capacity_submit_seq": null}],
            "control_interleavings": [],
            "capacities": capacities,
            "opportunity_counts": {"rows": [{"role": "irs", "regime": "clean", "protocol_owed": 2,
                "id_occupied": 0, "reference_ineligible": 0, "ended": 1}],
                "q": null, "generator_q": 2, "ledger_digest": hex(b""), "evidence_ids": []},
            "independent_checks": checks,
            "expected_failures": [],
            "unknown": unknown,
        });
        let events = vec![json!({"seq": 0, "at_sample": 128, "event": {"verdict":
            {"id": request(), "decision_digest": decision}}})];
        Self {
            script: script(),
            body,
            plans,
            ledger: records
                .into_iter()
                .enumerate()
                .map(|(i, r)| json!({"seq": i, "record": r}))
                .collect(),
            events,
            pcm: vec![row, default],
            extra: Vec::new(),
            drop: Vec::new(),
            keep_ledger_digest: false,
            checked: None,
        }
    }

    /// The valid case with passed decode, label and aggregate checks: the row
    /// reads CS2 and the default, which repeats it on slot 2, CS2 in the other shift.
    fn checked() -> Self {
        let mut c = Self::valid();
        let decodes = vec![
            (c.pcm[0].clone(), control(1, false), control(1, false)),
            (c.pcm[1].clone(), control(1, true), control(1, true)),
        ];
        c.checked = Some(Checked {
            decodes,
            pcm_status: "passed",
            labels_ok: true,
        });
        c.body["r5_join"] = json!({"deterministic": {"sha256": hex(b"deterministic"),
            "archive_record": {"passed": true,
                "counts": {"packet": 264, "control": 264, "grid": 264, "rolling": 264}}}});
        c.body["independent_checks"]["aggregate"] =
            json!({"status": "passed", "input_hash": hex(b"deterministic"), "receipt_hash": null});
        c.body["unknown"]
            .as_object_mut()
            .unwrap()
            .remove("independent_checks.aggregate.input_hash");
        c
    }

    /// The payload of the `n`th ledger record tagged `tag`.
    fn record(&mut self, tag: &str, n: usize) -> &mut Value {
        self.ledger
            .iter_mut()
            .filter_map(|l| l["record"].get_mut(tag))
            .nth(n)
            .unwrap()
    }

    fn plan(&mut self, tag: &str, n: usize) -> &mut Value {
        self.plans
            .iter_mut()
            .filter_map(|l| l.get_mut(tag))
            .nth(n)
            .unwrap()
    }

    fn renumber(&mut self) {
        for (i, l) in self.ledger.iter_mut().enumerate() {
            l["seq"] = json!(i);
        }
    }

    fn open(&self) -> Result<Fixture, FixtureError> {
        let temp = Temp::new();
        let (dir, _) = self.write_to(&temp.0)?;
        open(&dir, &temp.0.join("data"))
    }

    /// The fixture under `root`, its data under `root/data`.
    fn write_to(&self, root: &Path) -> Result<(PathBuf, Digest), FixtureError> {
        let data = root.join("data");
        fs::create_dir_all(&data).unwrap();
        fs::write(root.join("comparators.json"), b"{}").unwrap();
        let tape = wav(&[0; 128], 1, 48000, 16);
        fs::write(data.join("tape.wav"), &tape).unwrap();
        let mut body = self.body.clone();
        let mut entries = vec![
            json!({"name": "tape.wav", "digest": hex(&tape), "bytes": tape.len(),
            "frames": 128, "rate": 48000, "channels": 1, "format": "i16"}),
        ];
        for pcm in &self.pcm {
            let b = bytes(pcm);
            let name = format!("{}.f32", hex(&b));
            entries.push(json!({"name": name, "digest": hex(&b), "bytes": b.len(),
                "frames": pcm.len(), "rate": 48000, "channels": 1, "format": "f32"}));
            fs::write(data.join(name), b).unwrap();
        }
        body["data"] = json!(entries);
        let lines = |v: &[Value]| -> Vec<u8> {
            v.iter()
                .flat_map(|x| (canonical(x).unwrap() + "\n").into_bytes())
                .collect()
        };
        let ledger = lines(&self.ledger);
        if !self.keep_ledger_digest {
            body["opportunity_counts"]["ledger_digest"] = json!(hex(&ledger));
        }
        let (events, plans) = (lines(&self.events), lines(&self.plans));
        let mut files = vec![
            ("script.jsonl", self.script.clone()),
            ("events.jsonl", events.clone()),
            ("witness.jsonl", Vec::new()),
            ("final.json", b"{}".to_vec()),
            ("plans.jsonl", plans.clone()),
            ("ledger.jsonl", ledger),
        ];
        if let Some(k) = &self.checked {
            let waves: Vec<Value> = k
                .decodes
                .iter()
                .map(|(pcm, claim, decoded)| {
                    json!({"digest": hex(&bytes(pcm)), "claim": claim, "decoded": decoded})
                })
                .collect();
            let receipts = [
                (
                    "pcm",
                    checks::PCM_FILE,
                    json!({"waveforms": waves}),
                    plans,
                    k.pcm_status,
                ),
                (
                    "labels",
                    checks::LABELS_FILE,
                    json!({"rows": [{"ok": k.labels_ok}]}),
                    events,
                    "passed",
                ),
            ];
            for (check, name, receipt, input, status) in receipts {
                // An incomplete check read nothing: it keeps the valid case's nulls.
                if status == "incomplete" {
                    continue;
                }
                let receipt = canonical(&receipt).unwrap().into_bytes();
                body["independent_checks"][check] = json!({"status": status,
                    "input_hash": hex(&input), "receipt_hash": hex(&receipt)});
                let u = body["unknown"].as_object_mut().unwrap();
                u.remove(&format!("independent_checks.{check}.input_hash"));
                u.remove(&format!("independent_checks.{check}.receipt_hash"));
                files.push((name, receipt));
            }
        }
        files.extend(self.extra.iter().cloned());
        files.retain(|(n, _)| !self.drop.contains(n));
        write(root, body, &files)
    }
}

#[derive(Clone, Copy)]
enum Fault {
    Gap,
    Late,
}

/// T for opportunity 1's row: its S, ahead of map(cutoff 60,000).
const ROW_T_NS: i64 = 1_243_000_000;
/// Capture through sample 128, where the request line stands.
const BLOCK_NS: i64 = 2_666_666;

/// `Case::valid`'s fault case: the only capture block, which opportunity 1's
/// row reads, lost or held back past that row's T. Slot 1 diverges and slot 2
/// is default-only, its default unchanged.
fn fault_case(clean_id: Digest, fault: Fault) -> Case {
    let mut c = Case::valid();
    let (name, regime, cause, row, available) = match fault {
        Fault::Gap => (
            "gap-first-row-v1.jsonl",
            "gapped",
            "gap",
            json!({"seq": 0, "fault_id": 4, "source_block_seq": 0, "samples": [0, 128],
                "action": "gap", "gap": {"known": {"samples": 128}}, "delivery_delay_ns": null}),
            BLOCK_NS,
        ),
        Fault::Late => (
            "late-first-row-v1.jsonl",
            "late",
            "late",
            json!({"seq": 0, "fault_id": 4, "source_block_seq": 0, "samples": [0, 128],
                "action": "delay", "gap": null, "delivery_delay_ns": ROW_T_NS}),
            BLOCK_NS + ROW_T_NS,
        ),
    };
    let classification = json!({"version": "s1b-fault-classification-v1",
        "clean_fixture_id": to_hex(&clean_id),
        "rows": [{"opportunity_id": opp(1),
                  "requests": [{"id": request(), "t_ns": ROW_T_NS, "available_ns": available}],
                  "causes": [{"fault_id": 4, "cause": cause}]}],
        "divergence": opp(1), "default_only": [opp(2)]});
    let (script, classified) = (
        canonical(&row).unwrap() + "\n",
        canonical(&classification).unwrap(),
    );
    c.body["fault_script"] = json!({"name": name, "digest": hex(script.as_bytes()),
        "clean_fixture_id": to_hex(&clean_id), "classification_digest": hex(classified.as_bytes())});
    c.body["expected_failures"] = json!([{"fault_id": 4, "gate_id": "useful_decode",
        "expected_status": "failed", "opportunity_ids": [opp(1)],
        "allowed_divergence": "default-only from raster 1"}]);
    c.body["opportunity_counts"]["rows"][0]["regime"] = json!(regime);
    c.body["independent_checks"]["fault_classification"]["input_hash"] =
        json!(hex(classified.as_bytes()));
    c.body["unknown"]
        .as_object_mut()
        .unwrap()
        .remove("independent_checks.fault_classification.input_hash");
    c.plan("edge", 0)["selected"] = json!({"capsule": 1});
    for n in 0..3 {
        c.record("opportunity", n)["regime"] = json!(regime);
    }
    c.record("opportunity", 0)["useful_decode_expected"] = json!("failed");
    c.extra.push((name, script.into_bytes()));
    c.extra
        .push(("fault_classification.json", classified.into_bytes()));
    c
}

/// The clean case and its fault case, edited, side by side; the fault case opened.
fn open_fault(fault: Fault, edit: impl FnOnce(&mut Case)) -> Result<Fixture, FixtureError> {
    let temp = Temp::new();
    let (_, clean) = Case::valid().write_to(&temp.0).unwrap();
    let mut c = fault_case(clean, fault);
    edit(&mut c);
    let (dir, _) = c.write_to(&temp.0)?;
    open(&dir, &temp.0.join("data"))
}

#[track_caller]
fn refused(got: Result<Fixture, FixtureError>, what: &str) {
    match got {
        Err(FixtureError::Malformed { what: w, .. }) if w.contains(what) => {}
        other => panic!("expected a refusal naming {what:?}, got {other:?}"),
    }
}

#[test]
fn the_valid_fixture_opens_with_its_s1b_records() {
    let f = Case::valid().open().unwrap();
    let s = f.s1b.unwrap();
    assert_eq!(s.owed, 2);
    assert_eq!(s.history_samples, 4096);
    assert_eq!(s.unit_policy.id, "fixed-kind-k-v2");
    assert_eq!(s.plans.edges[0].selected, Selected::Row(0));
    assert_eq!(s.ledger.opportunities.len(), 3);
    assert_eq!(s.ledger.ends[0].end_id, 1);
    assert_eq!(s.calibrations[0].output_notice_ns, 5_000_000);
    assert_eq!(
        s.incomplete
            .iter()
            .filter(|x| x.starts_with("independent"))
            .count(),
        7
    );
    for k in ["bounds_file", "reserves_file", "opportunity_counts.q"] {
        assert!(s.incomplete.iter().any(|x| x == k), "{k}");
    }
    assert_eq!(f.plans.unwrap().0.len(), 1);
}

#[test]
fn a_negative_s1b_fixture_may_name_control_interleavings() {
    let mut c = Case::valid();
    c.body["kind"] = json!("negative");
    c.body["control_interleavings"] =
        json!([{"script_seq": 2, "request": request(), "after_unit": 16, "action": "cancel"}]);
    let s = c.open().unwrap().s1b.unwrap();
    assert_eq!(s.interleavings.len(), 1);
    assert!(!s.interleavings[0].reset);
}

#[test]
fn a_gapped_case_opens_against_its_clean_fixture() {
    let s = open_fault(Fault::Gap, |_| {}).unwrap().s1b.unwrap();
    assert_eq!(s.faults[0].action, s1b::FaultAction::Gap(Gap::Known(128)));
    let c = s.classification.unwrap();
    assert_eq!(c.regime, "gapped");
    assert_eq!(c.divergence.unwrap().raster_index, 1);
    assert_eq!(c.reached[&4].len(), 1);
    assert_eq!(
        c.default_only
            .iter()
            .map(|o| o.raster_index)
            .collect::<Vec<_>>(),
        [2]
    );
    assert_eq!(s.plans.edges[0].selected, Selected::Capsule(1));
}

#[test]
fn a_late_case_opens_against_its_clean_fixture() {
    let s = open_fault(Fault::Late, |_| {}).unwrap().s1b.unwrap();
    assert_eq!(s.classification.unwrap().regime, "late");
}

#[test]
fn a_fault_case_needs_its_clean_fixture_beside_it() {
    let temp = Temp::new();
    let c = fault_case(sha256(b"elsewhere"), Fault::Gap);
    let (dir, _) = c.write_to(&temp.0).unwrap();
    assert!(matches!(
        open(&dir, &temp.0.join("data")),
        Err(FixtureError::Io(_))
    ));
}

#[test]
fn a_delay_that_still_meets_t_reaches_no_row() {
    // Delivered 1 ns before T: the row stays fresh, so the case's divergence
    // and expected failure are not the replay's.
    let got = open_fault(Fault::Late, |c| {
        let row = json!({"seq": 0, "fault_id": 4, "source_block_seq": 0, "samples": [0, 128],
            "action": "delay", "gap": null, "delivery_delay_ns": ROW_T_NS - BLOCK_NS - 1});
        let b = canonical(&row).unwrap() + "\n";
        c.body["fault_script"]["digest"] = json!(hex(b.as_bytes()));
        c.extra[0].1 = b.into_bytes();
    });
    refused(got, "not the reader's replay");
}

macro_rules! fault_refuses {
    ($($name:ident: $fault:expr, $edit:expr => $what:expr;)*) => {$(
        #[test]
        fn $name() {
            let edit: &dyn Fn(&mut Case) = &$edit;
            refused(open_fault($fault, edit), $what);
        }
    )*};
}

fault_refuses! {
    the_classification_is_the_readers_replay: Fault::Gap, |c| {
        let mut v: Value = serde_json::from_slice(&c.extra[1].1).unwrap();
        v["rows"][0]["causes"] = json!([]);
        let b = canonical(&v).unwrap().into_bytes();
        c.body["fault_script"]["classification_digest"] = json!(hex(&b));
        c.body["independent_checks"]["fault_classification"]["input_hash"] = json!(hex(&b));
        c.extra[1].1 = b;
    } => "not the reader's replay";
    the_divergence_takes_the_default: Fault::Gap, |c| {
        c.plan("edge", 0)["selected"] = json!({"row": 0});
    } => "slot 1: plans";
    a_continuation_keeps_one_burst_length: Fault::Gap, |c| {
        let row = c.plan("row", 0)["waveform"].clone();
        let capsule = &mut c.plan("capsule", 1)["capsule"];
        capsule["waveform"] = row;
        capsule["frames"] = json!(4);
        capsule["max_key_samples"] = json!(4);
        *c.record("geometry", 1) = geometry(1, 120_000, 4, 4)["geometry"].clone();
    } => "one burst's length";
    the_clean_ledger_is_preserved: Fault::Gap, |c| {
        c.record("opportunity", 1)["classified_at_sample"] = json!(129);
    } => "is not the clean one";
    a_reached_row_expects_a_failed_decode: Fault::Gap, |c| {
        c.record("opportunity", 0)["useful_decode_expected"] = json!("fresh");
    } => "is not the clean one";
    every_reached_row_is_an_expected_failure: Fault::Gap, |c| {
        c.body["expected_failures"] = json!([]);
    } => "expected failures";
    the_events_are_the_clean_ones: Fault::Gap, |c| {
        c.events[0]["at_sample"] = json!(127);
    } => "events.jsonl";
    other_manifest_fields_are_the_clean_ones: Fault::Gap, |c| {
        c.body["publication_allowance_ns"] = json!(2_000_000);
    } => "publication_allowance_ns";
    a_fault_case_keeps_nominal_coordinates: Fault::Gap, |c| {
        let row = json!({"seq": 0, "fault_id": 4, "source_block_seq": 0, "samples": [0, 128],
            "action": "gap", "gap": {"unknown": {"uncertainty_samples": 8}},
            "delivery_delay_ns": null});
        let b = canonical(&row).unwrap() + "\n";
        c.body["fault_script"]["digest"] = json!(hex(b.as_bytes()));
        c.extra[0].1 = b.into_bytes();
    } => "its gaps are known";
    a_gap_loses_whole_blocks: Fault::Gap, |c| {
        let row = json!({"seq": 0, "fault_id": 4, "source_block_seq": 0, "samples": [0, 64],
            "action": "gap", "gap": {"known": {"samples": 64}}, "delivery_delay_ns": null});
        let b = canonical(&row).unwrap() + "\n";
        c.body["fault_script"]["digest"] = json!(hex(b.as_bytes()));
        c.extra[0].1 = b.into_bytes();
    } => "whole clean blocks";
}

#[test]
fn independent_checks_rest_on_their_receipts() {
    let s = Case::checked().open().unwrap().s1b.unwrap();
    for k in ["aggregate", "labels", "pcm"] {
        assert_eq!(s.checks.status[k], s1b::GateStatus::Passed, "{k}");
        assert!(
            !s.incomplete.contains(&format!("independent check {k}")),
            "{k}"
        );
    }
    assert_eq!(s.checks.decoded.len(), 2);
}

#[test]
fn a_failed_decode_is_evidence_not_a_refusal() {
    let mut c = Case::checked();
    let k = c.checked.as_mut().unwrap();
    k.decodes[0].2 = control(0, false);
    k.pcm_status = "failed";
    let s = c.open().unwrap().s1b.unwrap();
    assert_eq!(s.checks.status["pcm"], s1b::GateStatus::Failed);
    assert!(s.incomplete.contains(&"independent check pcm".to_owned()));
}

macro_rules! checked_refuses {
    ($($name:ident: $edit:expr => $what:expr;)*) => {$(
        #[test]
        fn $name() {
            let mut c = Case::checked();
            let edit: &dyn Fn(&mut Case) = &$edit;
            edit(&mut c);
            refused(c.open(), $what);
        }
    )*};
}

checked_refuses! {
    a_decode_that_differs_from_its_claim_does_not_pass: |c| {
        c.checked.as_mut().unwrap().decodes[0].2 = control(0, false);
    } => "pcm check's status";
    the_decode_covers_every_waveform_the_plans_name: |c| {
        c.checked.as_mut().unwrap().decodes.pop();
    } => "covers exactly";
    a_waveform_is_decoded_once: |c| {
        let k = c.checked.as_mut().unwrap();
        k.decodes.push(k.decodes[0].clone());
    } => "decoded twice";
    a_default_repeats_the_burst_selected_before_it: |c| {
        let k = c.checked.as_mut().unwrap();
        k.decodes[1].1 = control(1, false);
        k.decodes[1].2 = control(1, false);
    } => "slot 2: the default is not the burst selected before it";
    a_label_that_fails_does_not_pass: |c| {
        c.checked.as_mut().unwrap().labels_ok = false;
    } => "labels check's status";
    the_aggregate_needs_every_kinds_reads: |c| {
        c.body["r5_join"]["deterministic"]["archive_record"]["counts"]["grid"] = json!(263);
    } => "aggregate check's status";
    the_aggregate_reads_the_named_record: |c| {
        c.body["independent_checks"]["aggregate"]["input_hash"] = json!(hex(b"elsewhere"));
    } => "archived record";
    a_receipt_is_a_listed_file: |c| c.drop.push(checks::PCM_FILE) => "not a listed file";
    an_undecoded_burst_does_not_pass: |c| {
        let k = c.checked.as_mut().unwrap();
        k.decodes[0].1 = json!({"kind": "undecoded", "reads": 0});
        k.decodes[0].2 = json!({"kind": "undecoded", "reads": 0});
    } => "pcm check's status";
    an_incomplete_check_names_no_evidence: |c| {
        c.body["independent_checks"]["aggregate"]["status"] = json!("incomplete");
    } => "incomplete aggregate check names evidence";
}

/// The checked clean case and its fault case: after the divergence slot 2
/// repeats slot 1's default, CS2 in the other shift, a third waveform.
fn open_checked_fault(
    clean_edit: impl FnOnce(&mut Case),
    edit: impl FnOnce(&mut Case),
) -> Result<Fixture, FixtureError> {
    let temp = Temp::new();
    let mut clean = Case::checked();
    clean_edit(&mut clean);
    let (_, id) = clean.write_to(&temp.0).unwrap();
    let mut c = fault_case(id, Fault::Gap);
    let checked = Case::checked();
    let other = vec![0.0f32, 0.125, -0.125];
    c.plan("capsule", 1)["capsule"]["waveform"] = json!(hex(&bytes(&other)));
    c.body["capacities"]["waveform_bytes"] = json!(40);
    c.body["r5_join"] = checked.body["r5_join"].clone();
    c.body["independent_checks"]["aggregate"] =
        checked.body["independent_checks"]["aggregate"].clone();
    c.body["independent_checks"]["fault_classification"]["status"] = json!("passed");
    let u = c.body["unknown"].as_object_mut().unwrap();
    u.remove("independent_checks.aggregate.input_hash");
    let mut k = checked.checked.unwrap();
    k.decodes
        .push((other.clone(), control(1, false), control(1, false)));
    c.pcm.push(other);
    c.checked = Some(k);
    edit(&mut c);
    let (dir, _) = c.write_to(&temp.0)?;
    open(&dir, &temp.0.join("data"))
}

#[test]
fn a_fault_classification_passes_on_its_clean_episodes_checks() {
    let s = open_checked_fault(|_| {}, |_| {}).unwrap().s1b.unwrap();
    assert_eq!(
        s.checks.status["fault_classification"],
        s1b::GateStatus::Passed
    );
}

#[test]
fn a_fault_classification_does_not_pass_on_unchecked_waveforms() {
    let got = open_checked_fault(
        |c| c.checked.as_mut().unwrap().pcm_status = "incomplete",
        |_| {},
    );
    refused(got, "passes exactly when");
    let got = open_checked_fault(
        |c| {
            let k = c.checked.as_mut().unwrap();
            k.decodes[0].2 = control(0, false);
            k.pcm_status = "failed";
        },
        |_| {},
    );
    refused(got, "passes exactly when");
}

#[test]
fn a_continuation_repeats_the_burst_at_its_divergence() {
    let got = open_checked_fault(
        |_| {},
        |c| {
            let k = c.checked.as_mut().unwrap();
            k.decodes[2].1 = control(0, false);
            k.decodes[2].2 = control(0, false);
        },
    );
    refused(
        got,
        "slot 2: the default is not the burst selected before it",
    );
}

#[test]
fn version_two_bounds_parse_and_check_their_arithmetic() {
    let mut c = Case::valid();
    c.plans.push(bound(json!({})));
    let s = c.open().unwrap().s1b.unwrap();
    assert_eq!(s.plans.bounds[0].remaining_cpu_ns, Some(300));
}

fn bound(edit: Value) -> Value {
    let mut b = json!({"id": 0, "job_kind": "request", "kind": "control", "input_class": "clean",
        "phase": "start", "max_remaining_units": 51, "k": 25, "k_step_cpu_max_ns": 100,
        "dispatch_per_step_ns": 2, "remaining_cpu_ns": 300, "dispatch_ns": 6,
        "interference_ns": null, "platform_id": "macos", "host_id": "mac",
        "build_id": hex(b"build"), "policy_id": "fixed-kind-k-v2",
        "inventory_digest": hex(b"inventory"), "bootstrap_receipt": hex(b"receipt"),
        "evidence_class": "development", "evidence_ids": [], "status": "passed",
        "unknown": {"interference_ns": "kept separate"}});
    for (k, v) in edit.as_object().unwrap() {
        b[k] = v.clone();
    }
    json!({"bound": b})
}

#[test]
fn non_finite_pcm_is_refused() {
    let mut c = Case::valid();
    c.pcm[1][1] = f32::NAN;
    let w = hex(&bytes(&c.pcm[1]));
    for i in [1, 2] {
        c.plan("capsule", i - 1)["capsule"]["waveform"] = json!(w);
    }
    assert!(matches!(c.open(), Err(FixtureError::DataMismatch { .. })));
}

#[test]
fn ledger_lines_are_contiguously_sequenced() {
    let mut c = Case::valid();
    c.ledger[3]["seq"] = json!(9);
    assert!(matches!(c.open(), Err(FixtureError::Seq(_))));
}

macro_rules! refuses {
    ($($name:ident: $edit:expr => $what:expr;)*) => {$(
        #[test]
        fn $name() {
            let mut c = Case::valid();
            let edit: &dyn Fn(&mut Case) = &$edit;
            edit(&mut c);
            refused(c.open(), $what);
        }
    )*};
}

refuses! {
    // Manifest.
    s1b_is_schema_version_two: |c| {
        c.body["schema_version"] = json!(1);
        c.plans.retain(|l| l.get("row").or(l.get("capsule")).is_some());
    } => "schema_version";
    s1a_stays_schema_version_one: |c| c.body["kind"] = json!("s1a") => "schema_version";
    s1b_needs_its_plans: |c| c.drop.push("plans.jsonl") => "plans.jsonl";
    s1b_needs_its_ledger: |c| c.drop.push("ledger.jsonl") => "ledger.jsonl";
    a_negative_v2_needs_its_ledger: |c| {
        c.body["kind"] = json!("negative");
        c.drop.push("ledger.jsonl");
    } => "ledger.jsonl";
    version_two_names_the_s1b_pipeline: |c| c.body["pipeline"] = json!("s1a") => "pipeline";
    a_field_is_required: |c| {
        c.body.as_object_mut().unwrap().remove("publication_allowance_ns");
    } => "publication_allowance_ns";
    pacing_is_never_accelerated: |c| c.body["pacing"]["accelerated"] = json!(true) => "pacing";
    a_null_needs_an_unknown_reason: |c| {
        c.body["unknown"].as_object_mut().unwrap().remove("bounds_file");
    } => "every null has an unknown reason";
    an_unknown_reason_needs_a_null: |c| c.body["unknown"]["pacing"] = json!("stale") => "stale";
    an_unknown_field_is_refused: |c| c.body["pacing"]["speed"] = json!(2) => "unknown field speed";
    a_calibration_agrees_with_the_clock_profile: |c| {
        c.body["clock_profile"]["rate"] = json!([44100, 1]);
    } => "clock_profile's rate";
    output_notice_covers_a_block_and_slack: |c| {
        c.body["clock_calibrations"][0]["output_notice_ns"] = json!(2_916_666);
    } => "under one block";
    a_calibration_map_names_its_calibration: |c| {
        c.body["clock_calibrations"][0]["output_map"]["calibration_id"] = json!(1);
    } => "another calibration";
    a_calibration_quality_is_named: |c| {
        c.body["clock_calibrations"][0]["capture_map"]["quality"] = json!("good");
    } => "quality";
    some_calibration_is_required: |c| c.body["clock_calibrations"] = json!([]) => "no clock calibration";
    the_unit_policy_is_a_named_engine_policy: |c| {
        c.body["unit_policy"]["id"] = json!("fixed-kind-k-v9");
    } => "unit policy";
    units_per_step_are_the_named_policys: |c| {
        c.body["unit_policy"]["units_per_step"]["grid"] = json!(70);
    } => "differs from the named policy";
    a_bounds_file_is_a_listed_file: |c| {
        c.body["bounds_file"] = json!({"name": "bounds.jsonl", "digest": hex(b"x")});
        c.body["unknown"].as_object_mut().unwrap().remove("bounds_file");
    } => "not a listed file";
    a_pending_allocation_inventory_has_no_file: |c| {
        c.body["allocation_inventory_file"]["name"] = json!("alloc.json");
        c.body["unknown"].as_object_mut().unwrap().remove("allocation_inventory_file.name");
    } => "allocation inventory";
    every_request_has_a_completion_envelope: |c| {
        c.body["completion_envelopes"] = json!([]);
        c.body["unknown"].as_object_mut().unwrap().remove("completion_envelopes[*].evidence_id");
    } => "without a completion envelope";
    an_envelope_ends_by_eof: |c| {
        c.body["completion_envelopes"][0]["terminal_frontier_bound"] = json!(256);
    } => "from its release to EOF";
    history_is_recomputed_from_completion_frontiers: |c| {
        c.body["limits"]["history_samples"] = json!(8192);
    } => "history is the larger";
    the_capacities_are_complete: |c| {
        c.body["capacities"].as_object_mut().unwrap().remove("waveform_bytes");
    } => "waveform_bytes";
    capacities_count_the_script_requests: |c| c.body["capacities"]["requests"] = json!(2) => "capacities";
    a_lifetime_names_the_last_selection: |c| {
        c.body["output_lifetimes"][0]["last_selection"] = json!(opp(2));
    } => "last_selection";
    a_release_deadline_is_by_the_horizon: |c| {
        c.body["output_lifetimes"][0]["release_deadline_sample"] = json!(HORIZON + 1);
    } => "release deadline";
    a_capacity_submit_is_a_later_submit: |c| {
        c.body["output_lifetimes"][0]["capacity_submit_seq"] = json!(2);
    } => "release deadline";
    every_request_has_an_output_lifetime: |c| c.body["output_lifetimes"] = json!([]) => "output lifetime";
    clean_fixtures_carry_no_control_interleavings: |c| {
        c.body["control_interleavings"] =
            json!([{"script_seq": 2, "request": request(), "after_unit": 16, "action": "cancel"}]);
    } => "negative fixtures";
    an_interleaving_names_a_script_line: |c| {
        c.body["kind"] = json!("negative");
        c.body["control_interleavings"] =
            json!([{"script_seq": 99, "request": request(), "after_unit": 16, "action": "reset"}]);
    } => "names no script line";
    opportunity_counts_match_the_ledger: |c| {
        c.body["opportunity_counts"]["rows"][0]["ended"] = json!(0);
    } => "opportunity counts disagree";
    the_counts_bind_the_ledger_digest: |c| c.keep_ledger_digest = true => "opportunity counts disagree";
    a_checked_q_is_the_owed_count: |c| {
        c.body["opportunity_counts"]["q"] = json!(3);
        c.body["unknown"].as_object_mut().unwrap().remove("opportunity_counts.q");
    } => "opportunity counts disagree";
    an_episode_owes_some_opportunity: |c| {
        c.plans.clear();
        c.ledger.retain(|l| l["record"].get("geometry").is_none());
        c.renumber();
        for n in 0..2 {
            let o = c.record("opportunity", n);
            o["classification"] = json!("reference_ineligible");
            o["expected_outcome"] = json!("not_owed");
            for k in ["geometry_id", "default_capsule"] {
                o[k] = Value::Null;
            }
        }
        c.record("obligation_end", 0)["last_owed_id"] = Value::Null;
        c.body["output_lifetimes"][0]["last_selection"] = Value::Null;
        c.body["opportunity_counts"]["rows"][0]["protocol_owed"] = json!(0);
        c.body["opportunity_counts"]["rows"][0]["reference_ineligible"] = json!(2);
        c.body["opportunity_counts"]["generator_q"] = json!(0);
        c.pcm.clear();
        c.body["capacities"]["waveform_bytes"] = json!(0);
    } => "q = 0";
    every_independent_check_is_present: |c| {
        c.body["independent_checks"].as_object_mut().unwrap().remove("pcm");
        let u = c.body["unknown"].as_object_mut().unwrap();
        u.remove("independent_checks.pcm.input_hash");
        u.remove("independent_checks.pcm.receipt_hash");
    } => "pcm";
    a_check_status_is_named: |c| {
        c.body["independent_checks"]["labels"]["status"] = json!("ok");
    } => "status";
    an_expected_failure_names_a_scripted_fault: |c| {
        c.body["expected_failures"] = json!([{"fault_id": 4, "gate_id": "useful_decode",
            "expected_status": "failed", "opportunity_ids": [opp(1)], "allowed_divergence": "x"}]);
    } => "names no scripted fault";
    a_fault_row_carries_its_actions_payload: |c| {
        let row = json!({"seq": 0, "fault_id": 4, "source_block_seq": 0, "samples": [0, 128],
            "action": "delay", "gap": {"known": {"samples": 1}}, "delivery_delay_ns": 5});
        let b = canonical(&row).unwrap() + "\n";
        c.body["fault_script"] = json!({"name": "fault_script.jsonl", "digest": hex(b.as_bytes()),
            "clean_fixture_id": hex(b"clean"), "classification_digest": hex(b"classes")});
        c.extra.push(("fault_script.jsonl", b.into_bytes()));
    } => "exactly its action's payload";

    // Plans.
    an_unknown_plan_tag_is_refused: |c| c.plans.push(json!({"rule": {}})) => "plan tag";
    capsule_zero_is_the_terminal_sentinel: |c| {
        c.plan("capsule", 0)["capsule"]["capsule_id"] = json!(0);
    } => "positive and unique";
    a_capsule_fits_its_key_range: |c| {
        c.plan("capsule", 1)["capsule"]["max_key_samples"] = json!(2);
    } => "outruns its legal key range";
    a_row_fits_its_key_range: |c| {
        c.plan("capsule", 0)["capsule"]["max_key_samples"] = json!(3);
    } => "outruns its legal key range";
    a_row_requires_its_requests_decision: |c| {
        c.plan("row", 0)["required_decision"] = json!(hex(b"other"));
    } => "does not carry";
    a_binding_orders_exactly_its_rows: |c| c.plan("binding", 0)["row_order"] = json!([]) => "orders exactly";
    a_binding_defaults_to_its_capsule: |c| c.plan("binding", 0)["default_capsule"] = json!(2) => "binding's default";
    a_binding_watermark_is_a_script_control: |c| {
        c.plan("binding", 1)["required_control_seq"] = json!(1);
    } => "required_control_seq";
    a_capsule_needs_a_binding: |c| {
        c.plans.retain(|l| l.get("binding").is_none_or(|b| b["default_capsule"] != 2));
    } => "without a binding";
    an_edge_selects_what_its_opportunity_offers: |c| {
        c.plan("edge", 1)["selected"] = json!({"capsule": 1});
    } => "does not offer";
    a_selection_is_a_row_or_a_capsule: |c| {
        c.plan("edge", 1)["selected"] = json!({"waveform": 1});
    } => "selected is";
    an_edges_next_default_is_its_next_opportunitys: |c| {
        c.plan("edge", 0)["next_default"] = json!(1);
        c.plan("row", 0)["next_default"] = json!(1);
    } => "next default";
    an_edge_continues_or_ends: |c| c.plan("edge", 0)["obligation_end_id"] = json!(1) => "either continues or ends";
    an_edge_ends_at_a_ledger_end: |c| c.plan("edge", 1)["obligation_end_id"] = json!(5) => "no obligation end";
    every_row_is_a_recorded_selection: |c| {
        c.plan("edge", 0)["selected"] = json!({"capsule": 1});
    } => "no recorded edge selects";
    every_owed_opportunity_has_an_edge: |c| {
        c.plans.retain(|l| l.get("edge").is_none_or(|e| e["selected"] != json!({"capsule": 2})));
    } => "without a recorded edge";
    a_row_agrees_with_its_edge: |c| c.plan("row", 0)["transition_id"] = json!(5) => "disagrees with its edge";
    a_plan_waveform_is_listed_pcm: |c| {
        c.pcm.remove(0);
        c.body["capacities"]["waveform_bytes"] = json!(12);
    } => "is not listed PCM";
    a_request_bound_names_its_kind: |c| c.plans.push(bound(json!({"kind": null}))) => "names its kind";
    a_bound_multiplies_its_steps_by_its_step_maximum: |c| {
        c.plans.push(bound(json!({"remaining_cpu_ns": 51 * 100})));
    } => "⌈max_remaining_units ÷ k⌉";
    a_null_bound_field_has_its_reason: |c| c.plans.push(bound(json!({"unknown": {}}))) => "unknown reason";
    bound_ids_are_unique: |c| {
        c.plans.push(bound(json!({})));
        c.plans.push(bound(json!({})));
    } => "duplicate bound id";

    // Ledger.
    an_unknown_ledger_tag_is_refused: |c| {
        c.ledger.push(json!({"seq": 7, "record": {"note": {}}}));
    } => "ledger tag";
    provenance_is_defined_before_use: |c| {
        c.record("opportunity", 0)["provenance_id"] = json!(9);
    } => "provenance 9 is not defined";
    provenance_ids_are_unique: |c| {
        let p = c.ledger[0]["record"].clone();
        c.ledger.insert(1, json!({"seq": 0, "record": p}));
        c.renumber();
    } => "duplicate provenance";
    geometry_ids_are_unique: |c| c.record("geometry", 1)["id"] = json!(0) => "duplicate geometry id";
    geometry_is_defined_before_use: |c| {
        c.record("opportunity", 1)["geometry_id"] = json!(5);
    } => "geometry 5 is not defined";
    an_opportunity_is_this_sessions: |c| {
        c.record("opportunity", 0)["epoch"]["authority_gen"] = json!(2);
    } => "another session or epoch";
    id_occupied_needs_an_id_transaction: |c| {
        c.record("opportunity", 2)["classification"] = json!("id_occupied");
    } => "id_occupied";
    ended_rows_follow_an_obligation_end: |c| {
        c.ledger.swap(5, 6);
        c.renumber();
    } => "ended exactly after";
    an_owed_row_has_geometry: |c| c.record("opportunity", 1)["geometry_id"] = Value::Null => "lacks geometry";
    an_unowed_row_has_no_default: |c| c.record("opportunity", 2)["default_capsule"] = json!(2) => "not owed but has a default";
    an_owed_row_expects_a_hit: |c| c.record("opportunity", 1)["expected_outcome"] = json!("miss") => "expect a hit";
    a_completion_class_matches_the_requests: |c| {
        c.record("opportunity", 0)["completion_class"] = json!("none");
    } => "completion class exactly";
    an_opportunity_identity_is_unique: |c| {
        c.record("opportunity", 2)["opportunity_id"] = opp(2);
    } => "repeats an identity";
    every_raster_slot_has_a_row: |c| {
        c.record("opportunity", 2)["opportunity_id"] = opp(4);
    } => "a slot is missing";
    a_revision_supersedes_its_opportunitys_line: |c| {
        c.ledger.insert(5, json!({"seq": 0, "record": {"revision": {"opportunity_id": opp(2),
            "supersedes_seq": 2, "effective_sample": 128, "classification": "protocol_owed",
            "reference_reason": "x", "provenance_id": 0, "cause_evidence": []}}}));
        c.renumber();
    } => "supersedes";
    an_obligation_end_names_an_owed_opportunity: |c| {
        c.record("obligation_end", 0)["last_owed_id"] = opp(3);
    } => "last_owed_id";
    an_obligation_end_is_unique: |c| {
        let e = c.ledger[5]["record"].clone();
        c.ledger.insert(5, json!({"seq": 0, "record": e}));
        c.renumber();
    } => "duplicate obligation end";
    an_obligation_end_is_this_authoritys: |c| {
        c.record("obligation_end", 0)["authority_gen"] = json!(9);
    } => "authority_gen";
    a_required_request_is_in_the_script: |c| {
        c.record("opportunity", 0)["required_requests"] = json!([{"connect_gen": 1, "ordinal": 9}]);
    } => "unknown request";
    a_support_cutoff_is_its_requests: |c| c.record("opportunity", 0)["support_cutoff"] = json!(59_999) => "support cutoff";
    plans_are_for_owed_opportunities: |c| {
        let o = c.record("opportunity", 1);
        o["classification"] = json!("reference_ineligible");
        o["expected_outcome"] = json!("not_owed");
        o["default_capsule"] = Value::Null;
        c.body["opportunity_counts"]["rows"][0]["protocol_owed"] = json!(1);
        c.body["opportunity_counts"]["rows"][0]["reference_ineligible"] = json!(1);
        c.body["opportunity_counts"]["generator_q"] = json!(1);
        c.record("obligation_end", 0)["last_owed_id"] = opp(1);
    } => "not owed but has plans";
    an_owed_default_is_its_capsule: |c| c.record("opportunity", 1)["default_capsule"] = json!(1) => "default is not its capsule";
    prerequisites_are_its_own_plans: |c| c.record("opportunity", 1)["prerequisite_ids"] = json!([0]) => "names another's plan";
    q_is_the_mapped_d_less_notice: |c| c.record("geometry", 0)["Q_offset_ns"] = json!(ns(60_000)) => "Q = map(D)";
    s_is_q_less_the_margin: |c| {
        c.record("geometry", 0)["S_offset_ns"] = json!(ns(60_000) - 5_000_000);
    } => "S = Q - margin";
    u_is_the_default_end: |c| c.record("geometry", 0)["U_offset_ns"] = json!(ns(60_004)) => "K <= map(D) < U <= C";
    k_precedes_the_audio: |c| c.record("geometry", 1)["K_offset_ns"] = json!(ns(120_001)) => "K <= map(D) < U <= C";
    the_range_is_the_capsules_legal_range: |c| {
        c.record("geometry", 1)["sample_range"] = json!([120_000, 120_004]);
        c.record("geometry", 1)["C_offset_ns"] = json!(ns(120_004));
    } => "K <= map(D) < U <= C";
    geometry_rides_the_sixty_thousand_sample_grid: |c| {
        let g = c.record("geometry", 1);
        let d = 120_128;
        *g = geometry(1, d, 3, 3)["geometry"].clone();
    } => "off the 60,000-sample grid";
    a_revision_is_never_id_occupied: |c| {
        c.ledger.insert(5, json!({"seq": 0, "record": {"revision": {"opportunity_id": opp(2),
            "supersedes_seq": 4, "effective_sample": 128, "classification": "id_occupied",
            "reference_reason": "x", "provenance_id": 0, "cause_evidence": []}}}));
        c.renumber();
    } => "id_occupied";
    a_classification_is_named: |c| c.record("opportunity", 2)["classification"] = json!("spare") => "classification";
    a_role_is_named: |c| c.record("opportunity", 2)["role"] = json!("both") => "role";
    a_completion_class_is_named: |c| c.record("opportunity", 0)["completion_class"] = json!("ack") => "completion_class";
    a_reason_is_not_empty: |c| c.record("opportunity", 2)["reference_reason"] = json!("") => "empty string";
    a_geometry_names_its_calibration: |c| {
        c.record("geometry", 1)["calibration_id"] = json!(3);
    } => "names no calibration";
    calibration_ids_are_unique: |c| {
        let cal = c.body["clock_calibrations"][0].clone();
        c.body["clock_calibrations"].as_array_mut().unwrap().push(cal);
    } => "calibration ids";
    a_map_rate_is_positive: |c| {
        c.body["clock_calibrations"][0]["capture_map"]["rate"] = json!([-48000, 1]);
    } => "rate";
    an_allocation_inventory_is_a_listed_file: |c| {
        c.body["allocation_inventory_file"] = json!({"name": "alloc.json", "digest": hex(b"a"),
            "status": "inventoried"});
        let u = c.body["unknown"].as_object_mut().unwrap();
        u.remove("allocation_inventory_file.name");
        u.remove("allocation_inventory_file.digest");
    } => "allocation inventory is not a listed file";
    an_envelope_names_a_script_request: |c| {
        c.body["completion_envelopes"][0]["request"] = json!({"connect_gen": 1, "ordinal": 9});
    } => "an envelope for no script request";
    one_envelope_per_request: |c| {
        let e = c.body["completion_envelopes"][0].clone();
        c.body["completion_envelopes"].as_array_mut().unwrap().push(e);
    } => "one envelope per request";
    a_lifetime_names_a_script_request: |c| {
        c.body["output_lifetimes"][0]["request"] = json!({"connect_gen": 1, "ordinal": 9});
    } => "a lifetime for no script request";
    one_lifetime_per_request: |c| {
        let e = c.body["output_lifetimes"][0].clone();
        c.body["output_lifetimes"].as_array_mut().unwrap().push(e);
    } => "one output lifetime per request";
    an_interleaving_action_is_cancel_or_reset: |c| {
        c.body["kind"] = json!("negative");
        c.body["control_interleavings"] =
            json!([{"script_seq": 2, "request": request(), "after_unit": 16, "action": "clear"}]);
    } => "interleaving action";
    opportunity_count_rows_are_unique: |c| {
        let row = c.body["opportunity_counts"]["rows"][0].clone();
        c.body["opportunity_counts"]["rows"].as_array_mut().unwrap().push(row);
    } => "count rows repeat";
    an_expected_failure_names_a_ledger_opportunity: |c| {
        let row = json!({"seq": 0, "fault_id": 4, "source_block_seq": 0, "samples": [0, 128],
            "action": "delay", "gap": null, "delivery_delay_ns": 5});
        let b = canonical(&row).unwrap() + "\n";
        c.body["fault_script"] = json!({"name": "fault_script.jsonl", "digest": hex(b.as_bytes()),
            "clean_fixture_id": hex(b"clean"), "classification_digest": hex(b"classes")});
        c.extra.push(("fault_script.jsonl", b.into_bytes()));
        c.body["expected_failures"] = json!([{"fault_id": 4, "gate_id": "useful_decode",
            "expected_status": "failed", "opportunity_ids": [opp(9)], "allowed_divergence": "x"}]);
    } => "names no ledger opportunity";
    a_gap_is_known_or_unknown: |c| {
        let row = json!({"seq": 0, "fault_id": 4, "source_block_seq": 0, "samples": [0, 128],
            "action": "gap", "gap": {"partial": {"samples": 1}}, "delivery_delay_ns": null});
        let b = canonical(&row).unwrap() + "\n";
        c.body["fault_script"] = json!({"name": "fault_script.jsonl", "digest": hex(b.as_bytes()),
            "clean_fixture_id": hex(b"clean"), "classification_digest": hex(b"classes")});
        c.extra.push(("fault_script.jsonl", b.into_bytes()));
    } => "gap tag";
    plan_ids_are_unique: |c| {
        let r = c.plans[0].clone();
        c.plans.push(r);
    } => "duplicate plan id";
    one_capsule_per_opportunity_and_path: |c| {
        let mut cap = c.plans[2].clone();
        cap["capsule"]["capsule"]["capsule_id"] = json!(7);
        c.plans.push(cap);
    } => "two capsules";
    a_row_has_a_default_capsule: |c| {
        c.plan("row", 0)["opportunity_id"] = opp(3);
    } => "has no default capsule";
    one_binding_per_opportunity_and_path: |c| {
        let b = c.plans[4].clone();
        c.plans.push(b);
    } => "two bindings";
    an_edge_is_for_a_bound_opportunity: |c| c.plan("edge", 1)["opportunity_id"] = opp(3) => "unbound opportunity";
    a_binding_cites_ledger_provenance: |c| c.plan("binding", 0)["provenance_id"] = json!(4) => "binding provenance";
    an_edge_cites_ledger_provenance: |c| c.plan("edge", 0)["provenance_id"] = json!(4) => "edge provenance";
    plans_are_for_ledger_opportunities: |c| {
        let w = c.plan("capsule", 1)["capsule"]["waveform"].clone();
        c.plans.push(json!({"capsule": {"opportunity_id": opp(5), "path_id": 0, "capsule":
            {"capsule_id": 9, "waveform": w, "frames": 3, "max_key_samples": 3}}}));
        c.plans.push(json!({"binding": {"opportunity_id": opp(5), "path_id": 0, "row_order": [],
            "default_capsule": 9, "required_control_seq": 3, "provenance_id": 0}}));
        c.plans.push(json!({"edge": {"opportunity_id": opp(5), "path_id": 0,
            "selected": {"capsule": 9}, "transition_id": 2, "next_path_id": 0,
            "next_opportunity_id": null, "next_default": null, "obligation_end_id": 1,
            "credit_delta": 0, "provenance_id": 0}}));
    } => "plans for an opportunity the ledger does not owe";
    a_script_request_id_is_unique: |c| {
        let mut lines: Vec<Value> = c.script.split(|b| *b == b'\n').filter(|l| !l.is_empty())
            .map(|l| serde_json::from_slice(l).unwrap()).collect();
        let mut again = lines[2].clone();
        let eof = lines.pop().unwrap();
        again["seq"] = json!(4);
        lines.push(again);
        let mut eof = eof;
        eof["seq"] = json!(5);
        lines.push(eof);
        c.script = lines.iter().flat_map(|l| (canonical(l).unwrap() + "\n").into_bytes()).collect();
    } => "a script request id repeats";
    a_bound_k_is_positive: |c| c.plans.push(bound(json!({"k": 0}))) => "k";
    a_bound_job_kind_is_named: |c| c.plans.push(bound(json!({"job_kind": "render"}))) => "job_kind";
    a_bound_evidence_class_is_named: |c| {
        c.plans.push(bound(json!({"evidence_class": "measured"})));
    } => "evidence_class";
    geometry_lies_inside_its_output_map: |c| {
        *c.record("geometry", 1) = geometry(1, HORIZON, 3, 3)["geometry"].clone();
    } => "outside its output map";
}

/// Bounds for the valid case from another run of this build on this host:
/// its one control read polls at most 40 times, a step at most 100 µs. At
/// k = 25 that is one whole step and a partial one.
fn bootstrap(f: &Fixture) -> bounds::Bootstrap {
    let mut kinds = [bounds::Measured::default(); RxKind::ALL.len()];
    kinds[RxKind::Control as usize] = bounds::Measured {
        reads: 2,
        polls_max: 40,
        steps: 4,
        step_cpu_max_ns: 100_000,
        step_polls_max: 25,
    };
    let policy = hfmodem_engine::p1::UnitPolicy::FIXED_KIND_K_V2;
    bounds::Bootstrap {
        provenance: bounds::Provenance::here(
            &harness::config(f, 0, 0, false, Some(policy)),
            sha256(b"comparators.json"),
            bounds::input_class(f).unwrap(),
        ),
        run_id: "an earlier run".into(),
        fixture: f.id,
        policy,
        repeat: 1,
        dispatch_ns: (1_000, 2_000),
        kinds,
        sets: bounds::sets(f) as u64,
        ready: None,
        build: json!({}),
        platform: json!({}),
    }
}

/// As `bootstrap`, with the paced runner's ready-set trials: a step of
/// either job at most 3 µs.
fn bootstrap_ready(f: &Fixture) -> bounds::Bootstrap {
    let ready = |units_max| bounds::ReadyMeasured {
        jobs: 2,
        units_max,
        steps: 10,
        step_cpu_max_ns: 3_000,
        step_polls_max: 8,
        cold: 2,
    };
    bounds::Bootstrap {
        ready: Some([ready(33), ready(34)]),
        ..bootstrap(f)
    }
}

/// The valid case listing `b`'s bounds file and receipt.
fn with_bounds(b: &bounds::Bootstrap) -> Case {
    let mut c = Case::valid();
    let receipt = b.receipt();
    let rows = bounds::encode(&bounds::derive(&receipt).unwrap());
    c.body["bounds_file"] = json!({"name": bounds::BOUNDS_FILE, "digest": hex(&rows)});
    c.body["unknown"]
        .as_object_mut()
        .unwrap()
        .remove("bounds_file");
    c.extra.push((bounds::BOUNDS_FILE, rows));
    c.extra.push((bounds::RECEIPT_FILE, receipt));
    c
}

fn bootstrapped() -> (Fixture, bounds::Provenance) {
    let b = bootstrap(&Case::valid().open().unwrap());
    let f = with_bounds(&b).open().unwrap();
    (f, b.provenance)
}

const CONTROL: bounds::Need = bounds::Need {
    job_kind: s1b::JobKind::Request,
    kind: Some(RxKind::Control),
};
const READY_SETS: [&str; 2] = [
    "bound ready_set_build/start",
    "bound ready_set_publish/start",
];

#[test]
fn a_timed_episode_without_bounds_is_refused_as_incomplete_before_timing() {
    let f = Case::valid().open().unwrap();
    let expect = bootstrap(&f).provenance;
    let missing: Vec<String> = ["bounds_file", "bound request/control/start"]
        .into_iter()
        .chain(READY_SETS)
        .map(String::from)
        .collect();
    assert_eq!(
        bounds::preflight(&f, &expect, bounds::Run::Timed).unwrap_err(),
        bounds::Refusal::Incomplete(missing)
    );
    // A diagnostic run goes ahead, and none of its facts has a bound to earn credit with.
    let frozen = bounds::preflight(&f, &expect, bounds::Run::Diagnostic).unwrap();
    assert_eq!(frozen.remaining(CONTROL, 0), bounds::Remaining::Missing);
}

#[test]
fn bootstrap_bounds_admit_the_reads_while_ready_set_jobs_stay_missing() {
    let (f, expect) = bootstrapped();
    let s = f.s1b.as_ref().unwrap();
    let (name, rows) = s.bounds_file.as_ref().unwrap();
    assert_eq!((name.as_str(), rows.len()), (bounds::BOUNDS_FILE, 1));
    assert!(!s.incomplete.iter().any(|x| x == "bounds_file"));
    assert_eq!(
        bounds::preflight(&f, &expect, bounds::Run::Timed).unwrap_err(),
        bounds::Refusal::Incomplete(READY_SETS.map(String::from).to_vec())
    );
    let frozen = bounds::preflight(&f, &expect, bounds::Run::Diagnostic).unwrap();
    assert_eq!(frozen.missing, READY_SETS);
    let steps = |n: u64| bounds::Remaining::Bounded {
        cpu_ns: n * 100_000,
        dispatch_ns: n * 2_000,
    };
    assert_eq!(frozen.remaining(CONTROL, 0), steps(2));
    // A resume needs no bound of its own: the polls left are the start's
    // less those made, in steps of k.
    assert_eq!(frozen.remaining(CONTROL, 14), steps(2));
    assert_eq!(frozen.remaining(CONTROL, 15), steps(1));
    assert_eq!(frozen.remaining(CONTROL, 25), steps(1));
    assert_eq!(frozen.remaining(CONTROL, 39), steps(1));
    // A resume is one more poll at least, so none left is an overrun.
    assert_eq!(frozen.remaining(CONTROL, 40), bounds::Remaining::Overrun);
    assert_eq!(frozen.remaining(CONTROL, 41), bounds::Remaining::Overrun);
    let within = bounds::Remaining::Bounded {
        cpu_ns: 0,
        dispatch_ns: 0,
    };
    assert_eq!(frozen.finished(CONTROL, 40), within);
    assert_eq!(frozen.finished(CONTROL, 41), bounds::Remaining::Overrun);
    let build = bounds::Need {
        job_kind: s1b::JobKind::ReadySetBuild,
        kind: None,
    };
    assert_eq!(frozen.remaining(build, 0), bounds::Remaining::Missing);
}

/// A read cancelled in flight counts its abort poll, so after j steps of k it
/// stands at jk + 1; where that is its bound, `remaining` reads the zero-poll
/// step that delivers the verdict as an overrun. That step has its own rule:
/// one step of the kind's bound.
#[test]
fn the_step_delivering_a_verdict_cancelled_in_flight_is_one_step_never_an_overrun() {
    let (f, expect) = bootstrapped();
    let frozen = bounds::preflight(&f, &expect, bounds::Run::Diagnostic).unwrap();
    // The bound is 40 polls at k = 25; at 40, as a cancel can leave a read
    // whose bound is jk + 1, `remaining` has nothing left.
    assert_eq!(frozen.remaining(CONTROL, 40), bounds::Remaining::Overrun);
    let one = bounds::Remaining::Bounded {
        cpu_ns: 100_000,
        dispatch_ns: 2_000,
    };
    assert_eq!(frozen.cancelled(CONTROL), one);
    let build = bounds::Need {
        job_kind: s1b::JobKind::ReadySetBuild,
        kind: None,
    };
    assert_eq!(frozen.cancelled(build), bounds::Remaining::Missing);
}

/// `c` written under `root` beside S1's real comparator registry, which a
/// harness loader parses; the registry's path.
fn with_registry(c: &mut Case, root: &Path) -> (PathBuf, PathBuf) {
    let registry = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/comparators.json");
    c.body["comparators"]["digest"] = json!(hex(&fs::read(&registry).unwrap()));
    let (dir, _) = c.write_to(root).unwrap();
    fs::copy(&registry, root.join("comparators.json")).unwrap();
    (dir, registry)
}

/// The runner's preflight binds to the registry digest its loader took, so a
/// registry other than the bootstrap's is refused even when the file on disk
/// would have matched.
#[test]
fn the_runner_admits_by_the_loaders_registry_digest() {
    let temp = Temp::new();
    let b = bootstrap(&Case::valid().open().unwrap());
    let mut c = with_bounds(&b);
    let (dir, registry) = with_registry(&mut c, &temp.0);
    let mut l = harness::load_paced(&dir, &temp.0.join("data")).unwrap();
    assert_eq!(l.registry_digest, sha256(&fs::read(&registry).unwrap()));
    match bounds::admit(&l, bounds::Run::Diagnostic) {
        Err(bounds::Refusal::Invalid(e)) if e.contains("bounds are for comparators") => {}
        other => panic!("{other:?}"),
    }
    // The bootstrap's registry, as the loader would have hashed it.
    l.registry_digest = sha256(b"comparators.json");
    let frozen = bounds::admit(&l, bounds::Run::Diagnostic).unwrap();
    assert_ne!(frozen.remaining(CONTROL, 0), bounds::Remaining::Missing);
}

#[test]
fn a_script_that_aborts_a_read_in_flight_has_no_bootstrap() {
    let temp = Temp::new();
    let (dir, _) = with_registry(&mut Case::valid(), &temp.0);
    let mut l = harness::load_script(&dir, &temp.0.join("data")).unwrap();
    let s = l.fixture.s1b.as_mut().unwrap();
    s.interleavings.push(s1b::Interleaving {
        script_seq: 0,
        request: RequestId::new(1, 0),
        after_unit: 1,
        reset: false,
    });
    let policy = hfmodem_engine::p1::UnitPolicy::FIXED_KIND_K_V2;
    match bounds::Bootstrap::measure(&l, policy, 1, json!({}), &mut || Ok(())) {
        Err(e) => assert!(e.contains("cancels or resets mid-read"), "{e}"),
        Ok(_) => panic!("measured a mid-read abort"),
    }
}

#[test]
fn an_episode_refuses_bounds_of_another_host_build_policy_read_setting_or_input_class() {
    let (f, expect) = bootstrapped();
    let invalid = |expect: &bounds::Provenance, what: &str| match bounds::preflight(
        &f,
        expect,
        bounds::Run::Diagnostic,
    ) {
        Err(bounds::Refusal::Invalid(e)) if e.contains(what) => {}
        other => panic!("expected a refusal naming {what:?}, got {other:?}"),
    };
    let mut other = expect.clone();
    other.host_id = Some("elsewhere".into());
    invalid(&other, "bounds are for host_id");
    let mut other = expect.clone();
    other.build_id = Some(sha256(b"another build"));
    invalid(&other, "bounds are for build_id");
    let mut other = expect.clone();
    other.platform_id = "linux/aarch64/elsewhere".into();
    invalid(&other, "bounds are for platform_id");
    let mut other = expect.clone();
    other.policy_id = "fixed-kind-k-v1".into();
    invalid(&other, "the episode steps by fixed-kind-k-v2");
    let mut other = expect.clone();
    other.input_class = "tape:another".into();
    invalid(&other, "the episode's input class is");
    let mut other = expect.clone();
    other.reads.trials = true;
    invalid(&other, "bounds are for trials false; this run's is true");
    let mut other = expect.clone();
    other.reads.tones = hfmodem_engine::p1::Tones::Request;
    invalid(&other, "bounds are for tones stream; this run's is request");
    let mut other = expect.clone();
    other.reads.comparators = sha256(b"another registry");
    invalid(&other, "bounds are for comparators");
}

/// A fault case's class names its fault script, so its clean episode's
/// bounds are not its own. The reader holds a fault case's manifest to its
/// clean episode's, so those are the only bounds it can list: refused. With
/// none it is incomplete.
#[test]
fn a_fault_case_takes_no_bounds_from_its_clean_episode() {
    let temp = Temp::new();
    let (clean_dir, clean_id) = Case::valid().write_to(&temp.0).unwrap();
    let data = temp.0.join("data");
    let b = bootstrap(&open(&clean_dir, &data).unwrap());
    let (dir, _) = fault_case(clean_id, Fault::Gap).write_to(&temp.0).unwrap();
    let bare = open(&dir, &data).unwrap();
    let class = bounds::input_class(&bare).unwrap();
    assert_ne!(class, b.provenance.input_class);
    let expect = bounds::Provenance {
        input_class: class,
        ..b.provenance.clone()
    };
    match bounds::preflight(&bare, &expect, bounds::Run::Timed) {
        Err(bounds::Refusal::Incomplete(m)) => assert_eq!(m[0], "bounds_file"),
        other => panic!("{other:?}"),
    }
    let listed_clean = with_bounds(&b);
    let (_, listed_id) = listed_clean.write_to(&temp.0).unwrap();
    let mut c = fault_case(listed_id, Fault::Gap);
    c.body["bounds_file"] = listed_clean.body["bounds_file"].clone();
    c.body["unknown"]
        .as_object_mut()
        .unwrap()
        .remove("bounds_file");
    c.extra.extend(listed_clean.extra.iter().cloned());
    let (dir, _) = c.write_to(&temp.0).unwrap();
    let listed = open(&dir, &data).unwrap();
    assert_eq!(bounds::input_class(&listed).unwrap(), expect.input_class);
    for run in [bounds::Run::Timed, bounds::Run::Diagnostic] {
        match bounds::preflight(&listed, &expect, run) {
            Err(bounds::Refusal::Invalid(e)) if e.contains("bounds are for input_class") => {}
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn bounds_without_their_receipt_admit_nothing() {
    let b = bootstrap(&Case::valid().open().unwrap());
    let mut c = with_bounds(&b);
    c.drop.push(bounds::RECEIPT_FILE);
    let f = c.open().unwrap();
    match bounds::preflight(&f, &b.provenance, bounds::Run::Diagnostic) {
        Err(bounds::Refusal::Invalid(e)) if e.contains("which the fixture does not list") => {}
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_bounds_file_holds_only_unique_bound_lines() {
    let b = bootstrap(&Case::valid().open().unwrap());
    let mut rows = bounds::encode(&bounds::derive(&b.receipt()).unwrap());
    rows.extend(rows.clone());
    assert!(matches!(
        s1b::decode_bounds(&rows, bounds::BOUNDS_FILE),
        Err(FixtureError::Malformed { what, .. }) if what.contains("duplicate bound id")
    ));
    let plan = canonical(&Case::valid().plans[0]).unwrap() + "\n";
    assert!(matches!(
        s1b::decode_bounds(plan.as_bytes(), bounds::BOUNDS_FILE),
        Err(FixtureError::Malformed { what, .. }) if what.contains("bound lines")
    ));
}

const BUILD: bounds::Need = bounds::Need {
    job_kind: s1b::JobKind::ReadySetBuild,
    kind: None,
};
const PUBLISH: bounds::Need = bounds::Need {
    job_kind: s1b::JobKind::ReadySetPublish,
    kind: None,
};

/// With the ready-set trials in its receipt, a timed episode with bindings
/// is admitted: each job's bound is ⌈structural units ÷ 8⌉ = 5 steps.
#[test]
fn a_timed_episode_with_bindings_admits_its_ready_set_bounds() {
    let f = Case::valid().open().unwrap();
    let b = bootstrap_ready(&f);
    let f = with_bounds(&b).open().unwrap();
    let frozen = bounds::preflight(&f, &b.provenance, bounds::Run::Timed).unwrap();
    assert!(frozen.missing.is_empty());
    let steps = |n: u64| bounds::Remaining::Bounded {
        cpu_ns: n * 3_000,
        dispatch_ns: n * 2_000,
    };
    for need in [BUILD, PUBLISH] {
        assert_eq!(frozen.remaining(need, 0), steps(5));
        assert_eq!(frozen.remaining(need, 32), steps(1));
        assert_eq!(frozen.finished(need, 33), steps(0));
    }
    assert_eq!(frozen.remaining(BUILD, 33), bounds::Remaining::Overrun);
    assert_eq!(frozen.finished(BUILD, 34), bounds::Remaining::Overrun);
    assert_eq!(frozen.finished(PUBLISH, 34), steps(0));
    assert_eq!(frozen.finished(PUBLISH, 35), bounds::Remaining::Overrun);
}

/// A receipt without the ready-set trials says so, and a timed preflight
/// names each missing row.
#[test]
fn a_receipt_without_ready_set_trials_leaves_the_episode_incomplete_naming_them() {
    let f = Case::valid().open().unwrap();
    let b = bootstrap(&f);
    let v: Value = serde_json::from_slice(&b.receipt()).unwrap();
    for job in ["ready_set_build", "ready_set_publish"] {
        assert_eq!(v["unmeasured"][job], "no ready-set trials ran");
    }
    let f = with_bounds(&b).open().unwrap();
    assert_eq!(
        bounds::preflight(&f, &b.provenance, bounds::Run::Timed).unwrap_err(),
        bounds::Refusal::Incomplete(READY_SETS.map(String::from).to_vec())
    );
}

/// A binding builds a set only when it has rows and each row's read is
/// requested; an episode that builds none needs no ready-set bound.
#[test]
fn only_a_binding_whose_rows_are_all_read_builds_a_set() {
    let f = Case::valid().open().unwrap();
    assert_eq!(bounds::sets(&f), 1);
    let ready = |f: &Fixture| bounds::needs(f).iter().any(|n| n.kind.is_none());
    assert!(ready(&f));
    let mut empty = Case::valid().open().unwrap();
    empty.s1b.as_mut().unwrap().plans.bindings[0]
        .row_order
        .clear();
    assert_eq!(bounds::sets(&empty), 0);
    assert!(!ready(&empty));
    let mut unread = Case::valid().open().unwrap();
    unread.plans.as_mut().unwrap().0[0].required_request = RequestId::new(9, 9);
    assert_eq!(bounds::sets(&unread), 0);
    assert!(!ready(&unread));
    let rows = &f.plans.as_ref().unwrap().0;
    let bindings = &f.s1b.as_ref().unwrap().plans.bindings;
    assert!(s1b::builds_set(&bindings[0], rows, |_| true));
    assert!(!s1b::builds_set(&bindings[0], rows, |_| false));
    assert!(!s1b::builds_set(&bindings[1], rows, |_| true));
}

/// The class binds the binding lines, which set the sets, their rows and the
/// ring's slots; a row, edge or bound line leaves it alone.
#[test]
fn a_binding_line_changes_the_input_class_and_no_other_plans_line_does() {
    let class = bounds::input_class(&Case::valid().open().unwrap()).unwrap();
    let edited = |tag: &str, edit: &dyn Fn(&mut Value)| {
        let mut f = Case::valid().open().unwrap();
        let text = String::from_utf8(f.files["plans.jsonl"].clone()).unwrap();
        let mut lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        match lines.iter_mut().find(|l| l.get(tag).is_some()) {
            Some(l) => edit(&mut l[tag]),
            None => {
                let mut l = json!({ tag: {} });
                edit(&mut l[tag]);
                lines.push(l);
            }
        }
        let bytes = lines
            .iter()
            .flat_map(|l| (canonical(l).unwrap() + "\n").into_bytes())
            .collect();
        f.files.insert("plans.jsonl".into(), bytes);
        bounds::input_class(&f).unwrap()
    };
    assert_ne!(
        edited("binding", &|b| b["required_control_seq"] = json!(1)),
        class
    );
    assert_eq!(edited("row", &|r| r["frames"] = json!(7)), class);
    assert_eq!(edited("edge", &|e| e["credit_delta"] = json!(3)), class);
    assert_eq!(
        edited("bound", &|b| *b = bound(json!({}))["bound"].clone()),
        class
    );
}

/// Bounds `hfmodem-s1a bounds` wrote are refused by name in timed and
/// diagnostic runs alike; any other foreign schema is not a receipt. Two old
/// files cannot say so: one whose receipt the fixture does not list, and an
/// empty one, which names no receipt and reads as incomplete.
#[test]
fn bounds_made_by_hfmodem_s1a_name_the_command_that_replaced_it() {
    let f = Case::valid().open().unwrap();
    let b = bootstrap_ready(&f);
    let receipt = b.receipt();
    let rows = bounds::encode(&bounds::derive(&receipt).unwrap());
    let as_schema = |schema: &str| {
        let mut v: Value = serde_json::from_slice(&receipt).unwrap();
        v["schema"] = json!(schema);
        let old = canonical(&v).unwrap().into_bytes();
        let old_rows = String::from_utf8(rows.clone())
            .unwrap()
            .replace(&hex(&receipt), &hex(&old))
            .into_bytes();
        (old, old_rows)
    };
    let listing = |rows: &[u8], receipt: Option<&[u8]>| {
        let mut c = Case::valid();
        c.body["bounds_file"] = json!({"name": bounds::BOUNDS_FILE, "digest": hex(rows)});
        c.body["unknown"]
            .as_object_mut()
            .unwrap()
            .remove("bounds_file");
        c.extra.push((bounds::BOUNDS_FILE, rows.to_vec()));
        if let Some(r) = receipt {
            c.extra.push((bounds::RECEIPT_FILE, r.to_vec()));
        }
        c.open().unwrap()
    };
    let (old, old_rows) = as_schema(bounds::RECEIPT_SCHEMA_S1A);
    assert_eq!(bounds::derive(&old).unwrap_err(), bounds::FROM_S1A);
    assert_eq!(
        bounds::read(&old_rows, &old, &b.provenance).unwrap_err(),
        bounds::FROM_S1A
    );
    let listed = listing(&old_rows, Some(&old));
    for run in [bounds::Run::Timed, bounds::Run::Diagnostic] {
        assert_eq!(
            bounds::preflight(&listed, &b.provenance, run).unwrap_err(),
            bounds::Refusal::Invalid(bounds::FROM_S1A.into())
        );
    }
    let (other, other_rows) = as_schema("hfmodem-s1b-bootstrap-v0");
    assert_eq!(
        bounds::read(&other_rows, &other, &b.provenance).unwrap_err(),
        "not a bootstrap receipt"
    );
    match bounds::preflight(&listing(&old_rows, None), &b.provenance, bounds::Run::Timed) {
        Err(bounds::Refusal::Invalid(e)) => assert!(e.contains("does not list"), "{e}"),
        other => panic!("{other:?}"),
    }
    match bounds::preflight(&listing(b"", None), &b.provenance, bounds::Run::Timed) {
        Err(bounds::Refusal::Incomplete(m)) => assert_eq!(m.len(), 3, "{m:?}"),
        other => panic!("{other:?}"),
    }
}
