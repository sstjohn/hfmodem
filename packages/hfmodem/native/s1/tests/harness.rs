// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
mod common;

use std::{env, fs, path::Path};

use common::*;
use hfmodem_engine::{boundary::*, p1::UnitPolicy};
use hfmodem_s1::{
    bounds::{self, Bootstrap},
    compare,
    digest::{self, sha256, to_hex},
    fake,
    fixture::{self, Op, ScriptLine, encode_script},
    meter,
    model::{self, JobKind, Release},
    outputs, units,
};
use serde_json::{Value, json};

#[allow(dead_code)]
#[path = "../src/harness.rs"]
mod harness;
use harness::Loaded;
#[allow(dead_code)]
#[path = "../../engine/test-support/fingerprint.rs"]
mod fingerprint;
use fingerprint::Fingerprint;

// Exact encoding after dropping every numeric field retains kinds, ordering,
// option presence, vector lengths and every discrete decision/payload field.
fn output_evidence(output: Option<&RxOutputs>) -> (Option<Vec<u8>>, Fingerprint) {
    let mut f = Fingerprint::new();
    let Some(output) = output else {
        return (None, f);
    };
    fn floats(value: &Value, field: &str, f: &mut Fingerprint) {
        match value {
            Value::Object(values) => {
                for (key, value) in values {
                    floats(value, key, f);
                }
            }
            Value::Array(values) => {
                for value in values {
                    floats(value, field, f);
                }
            }
            Value::String(value)
                if [
                    "p1",
                    "wide",
                    "centres",
                    "position_s",
                    "excess",
                    "offset_s",
                    "value",
                    "t_s",
                    "offset_hz",
                    "ms",
                    "concurrency",
                    "weaker_db",
                ]
                .contains(&field) =>
            {
                f.push(f64::from_bits(u64::from_str_radix(value, 16).unwrap()))
            }
            _ => {}
        }
    }
    floats(&outputs::to_json(output), "", &mut f);
    let paths: serde_json::Map<_, _> = compare::FLOAT_PATHS
        .into_iter()
        .map(|path| (path.to_owned(), json!({"comparator": {"abs": {}}})))
        .collect();
    let bounded = outputs::Bounded::from_registry(&json!({"paths": paths})).unwrap();
    (Some(outputs::encode(output, &bounded)), f)
}

fn assert_outputs_close(expected: Option<&RxOutputs>, actual: Option<&RxOutputs>) {
    let (expected_shape, expected_floats) = output_evidence(expected);
    let (actual_shape, actual_floats) = output_evidence(actual);
    assert_eq!(
        actual_shape, expected_shape,
        "discrete output and numeric shape"
    );
    assert!(
        actual_floats.matches(&expected_floats),
        "numeric output fingerprint differs"
    );
}

fn assert_sessions_close(expected: &harness::Session, actual: &harness::Session) {
    assert_eq!(actual.verdicts.len(), expected.verdicts.len());
    for (a, e) in actual.verdicts.iter().zip(&expected.verdicts) {
        assert_eq!(a.verdict.id, e.verdict.id);
        assert_outputs_close(e.outputs.as_ref(), a.outputs.as_ref());
    }
}

fn assert_isolated_close(
    l: &Loaded,
    expected: &harness::Session,
    policy: Option<UnitPolicy>,
) -> Vec<Value> {
    let mut observed = 0;
    let (rows, _, _) = harness::isolated_observed(l, expected, policy, |id, _, output| {
        let reference = expected
            .verdicts
            .iter()
            .find(|v| v.verdict.id == id)
            .unwrap();
        assert_outputs_close(reference.outputs.as_ref(), output);
        observed += 1;
    })
    .unwrap();
    assert_eq!(
        observed,
        2 * expected.verdicts.len(),
        "both cold and warm numeric outputs"
    );
    rows
}

fn assert_events_close(expected: &[Value], actual: &[Value]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        let (mut a, mut e) = (a.clone(), e.clone());
        if let (Some(av), Some(ev)) = (a["event"].get_mut("verdict"), e["event"].get_mut("verdict"))
        {
            let ao = if av["outputs"].is_null() {
                None
            } else {
                Some(outputs::from_json(&av["outputs"]).unwrap())
            };
            let eo = if ev["outputs"].is_null() {
                None
            } else {
                Some(outputs::from_json(&ev["outputs"]).unwrap())
            };
            assert_outputs_close(eo.as_ref(), ao.as_ref());
            for v in [av, ev] {
                let v = v.as_object_mut().unwrap();
                if matches!(
                    eo.as_ref(),
                    Some(
                        RxOutputs::Profile { .. }
                            | RxOutputs::Grid { .. }
                            | RxOutputs::Acquire { .. }
                            | RxOutputs::Timing(_)
                            | RxOutputs::Rolling(_)
                    )
                ) {
                    // These hashes include float bytes; compare their decoded
                    // outputs above instead. Discrete and absent outputs stay exact.
                    v.remove("bits_digest");
                    v.remove("decision_digest");
                }
                v.remove("outputs");
            }
        }
        assert_eq!(a, e, "non-numeric event fields");
    }
}

#[test]
fn event_comparison_keeps_discrete_digests_exact() {
    for output in [
        Value::Null,
        json!({"packet": {"packet": null, "ops": [], "memory_version": 0}}),
        json!({"control": {"control": null, "source": null}}),
    ] {
        let event = json!({"event": {"verdict": {
            "outputs": output, "bits_digest": "bits", "decision_digest": "decision",
            "trials": {"count": 0, "digest": "trials"}
        }}});
        assert_events_close(&[event.clone()], &[event.clone()]);
        for field in ["bits_digest", "decision_digest", "trials"] {
            let mut changed = event.clone();
            if field == "trials" {
                changed["event"]["verdict"]["trials"]["digest"] = json!("changed");
            } else {
                changed["event"]["verdict"][field] = json!("changed");
            }
            assert!(
                std::panic::catch_unwind(|| {
                    assert_events_close(&[event.clone()], &[changed]);
                })
                .is_err(),
                "accepted changed {field} for {output}"
            );
        }
    }
}

#[test]
fn event_comparison_tolerates_float_outputs_and_their_digests() {
    let event = |value, digest| {
        json!({"event": {"verdict": {
            "outputs": outputs::to_json(&RxOutputs::Timing(Some(value))),
            "bits_digest": digest, "decision_digest": digest,
            "trials": {"count": 0, "digest": "trials"}
        }}})
    };
    let expected = event(1.0, "expected");
    let actual = event(1.0 + 1e-15, "actual");
    assert_events_close(&[expected.clone()], &[actual.clone()]);
    let mut changed = actual;
    changed["event"]["verdict"]["trials"]["digest"] = json!("changed");
    assert!(
        std::panic::catch_unwind(|| {
            assert_events_close(&[expected], &[changed]);
        })
        .is_err()
    );
}

#[test]
fn harness_fingerprint_rejects_a_changed_sample_block() {
    let profile = |gain| RxOutputs::Profile {
        p1: (0..96)
            .map(|i| if (48..96).contains(&i) { gain } else { 1.0 })
            .collect(),
        wide: vec![],
        centres: vec![],
    };
    let (_, reference) = output_evidence(Some(&profile(1.0)));
    let (_, changed) = output_evidence(Some(&profile(1.001)));
    assert!(!changed.matches(&reference));
}

const EOF: i64 = 192_000;

fn registry() -> Vec<u8> {
    include_bytes!("fixtures/comparators.json").to_vec()
}

fn common() -> Common {
    Common {
        duration_s: 0.12,
        acquire_hop_s: 0.00125,
        acquire_span_s: 0.139,
        frequencies: [Rational::integer(1400), Rational::integer(1600)],
    }
}

fn request(ordinal: u32, support: SampleRange, release: i64, cutoff: i64, params: RxParams) -> Op {
    Op::Request(RxRequest {
        id: RequestId::new(1, ordinal),
        support,
        valid: support,
        release_sample: release,
        cutoff_sample: cutoff,
        common: common(),
        params,
    })
}

/// Reset, blocks to 96,000, a packet and a control read with commits, a
/// clear, blocks to EOF, then a rolling read of backlog after EOF.
fn script() -> Vec<ScriptLine> {
    let mut ops = vec![(
        0,
        Op::Reset {
            connect_gen: 1,
            start: 0,
        },
    )];
    let blocks = |ops: &mut Vec<(i64, Op)>, from: i64, to: i64| {
        for end in (from + 128..=to).step_by(128) {
            ops.push((end, Op::Block { frames: 128 }));
        }
    };
    blocks(&mut ops, 0, 96_000);
    let read = range(36_000, 96_000);
    ops.push((96_000, request(0, read, 96_000, 150_000, RxParams::Packet)));
    ops.push((96_000, Op::Commit(RequestId::new(1, 0))));
    ops.push((
        96_000,
        request(1, read, 96_000, 151_000, RxParams::Control { at_s: 0.1 }),
    ));
    ops.push((96_000, Op::Commit(RequestId::new(1, 1))));
    ops.push((96_000, Op::ClearMemory));
    blocks(&mut ops, 96_000, EOF);
    ops.push((EOF, Op::Eof { final_sample: EOF }));
    let rolling = RxParams::Rolling {
        acquiring: true,
        linked: false,
        mycall: b"W9SSJ".iter().copied().collect(),
        strict: false,
        cs_max_errors: 0,
    };
    ops.push((
        EOF,
        request(2, range(150_000, 174_000), EOF, 252_000, rolling),
    ));
    ops.push((EOF, Op::Commit(RequestId::new(1, 2))));
    ops.into_iter()
        .enumerate()
        .map(|(i, (at_sample, op))| ScriptLine {
            seq: i as u64,
            at_sample,
            op,
        })
        .collect()
}

fn lines(values: &[Value]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| {
            let mut l = fixture::canonical(v).unwrap().into_bytes();
            l.push(b'\n');
            l
        })
        .collect()
}

/// A hand-built S1a fixture over a noise tape; `events` are its expected events.
fn write(
    temp: &Temp,
    root: &str,
    events: &[Value],
    script: &[ScriptLine],
) -> (std::path::PathBuf, std::path::PathBuf) {
    let root = temp.0.join(root);
    let data = temp.0.join("data");
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&data).unwrap();
    let mut rng = Rng(7);
    let samples: Vec<i16> = (0..EOF).map(|_| (rng.next() >> 52) as i16 - 2048).collect();
    let tape = wav(&samples, 1, 48_000, 16);
    fs::write(data.join("tape.wav"), &tape).unwrap();
    let registry = registry();
    fs::write(root.join("comparators.json"), &registry).unwrap();
    let digest = to_hex(&sha256(b"reference"));
    let body = json!({
        "schema_version": 1,
        "kind": "s1a",
        "data": [{"name": "tape.wav", "digest": to_hex(&sha256(&tape)), "bytes": tape.len(),
                  "frames": EOF, "rate": 48000, "channels": 1, "format": "i16"}],
        "capture": {"stream": "tape.wav"},
        "comparators": {"digest": to_hex(&sha256(&registry))},
        "session_id": format!("{:032x}", 1u128),
        "config_gen": 1,
        "authority_gen": 1,
        "grid_epoch": 0,
        "limits": {"history_samples": 200_704, "tone_history_samples": 200_704, "hann_cache_blocks": 4096},
        "horizon_sample": 312_000,
        "reference": {"source_revision": "test", "normalized_ast_digest": digest,
                      "rx_fingerprint": "test", "argv": [], "forced_python_paths": []},
        "generator": {"path": "tests/harness.rs", "revision": "test", "digest": digest},
        "arithmetic_id": "p1-f32-scalar-h64-stream-v1",
        "clock_profile": {},
        "initial_state": {},
        "r5_join": {},
        "r5_exact": false,
        "labels": {"workload": "a hand-built test workload"},
        "unresolved": [],
    });
    let files = [
        ("script.jsonl", encode_script(script).unwrap()),
        ("events.jsonl", lines(events)),
        ("witness.jsonl", Vec::new()),
        ("final.json", b"{}".to_vec()),
    ];
    let (dir, _) = fixture::write(&root, body, &files).unwrap();
    (dir, data)
}

fn load(temp: &Temp, root: &str, events: &[Value]) -> Loaded {
    let (dir, data) = write(temp, root, events, &script());
    harness::load(&dir, &data).unwrap()
}

#[test]
fn a_session_serves_the_script_and_the_model_follows_the_job_table() {
    let temp = Temp::new();
    let l = load(&temp, "first", &[]);
    let s = harness::session(&l, false, false, 1 << 16, true, None).unwrap();
    let actual = s.events(EOF);
    let tags: Vec<&str> = actual
        .iter()
        .map(|e| {
            e["event"]
                .as_object()
                .unwrap()
                .keys()
                .next()
                .unwrap()
                .as_str()
        })
        .collect();
    assert_eq!(
        tags,
        [
            "reset",
            "verdict",
            "disposition",
            "verdict",
            "disposition",
            "verdict",
            "disposition",
            "eof_drained"
        ]
    );
    assert_eq!(actual[7]["at_sample"], EOF);
    assert_eq!(s.pre_states.len(), 3);
    assert!(s.requests[2].1, "the rolling read follows EOF");

    let ingests: Vec<usize> = (0..s.jobs.len())
        .filter(|&j| s.jobs[j].kind == JobKind::Ingest)
        .collect();
    assert_eq!(ingests.len(), (EOF / 128) as usize);
    assert_eq!(s.jobs[ingests[0]].deadline_sample, 256);
    assert_eq!(
        s.jobs[*ingests.last().unwrap()].deadline_sample,
        EOF + 60_000
    );
    let jobs = &s.jobs;
    let of = |k: JobKind| (0..jobs.len()).filter(move |&j| jobs[j].kind == k);
    let reset = of(JobKind::Reset).next().unwrap();
    assert_eq!(s.jobs[reset].deadline_sample, 150_000);
    assert_eq!(s.jobs[reset].segments.len(), 2);
    let requests: Vec<usize> = of(JobKind::Request).collect();
    let packet = &s.jobs[requests[0]];
    assert_eq!(packet.release, Release::Sample(96_000));
    assert_eq!(packet.deadline_sample, 150_000);
    assert!(packet.deps.contains(&reset));
    let covering = ingests
        .iter()
        .copied()
        .find(|&j| s.jobs[j].release == Release::Sample(96_000));
    assert!(packet.deps.contains(&covering.unwrap()));
    let releases: Vec<usize> = of(JobKind::Release).collect();
    assert_eq!(
        s.jobs[releases[0]].release,
        Release::Completion(requests[0])
    );
    assert_eq!(s.jobs[releases[0]].deadline_sample, 151_000);
    assert_eq!(s.jobs[releases[2]].deadline_sample, 312_000);
    let states: Vec<usize> = of(JobKind::State).collect();
    assert_eq!(states.len(), 4);
    assert_eq!(s.jobs[states[0]].deps, vec![requests[0]]);
    assert_eq!(s.jobs[states[0]].deadline_sample, 151_000);
    assert_eq!(
        s.jobs[states[2]].deadline_sample, 252_000,
        "the clear waits for the rolling cutoff"
    );
    assert_eq!(s.jobs[states[3]].deadline_sample, 312_000);
    let finish = of(JobKind::Finish).next().unwrap();
    assert_eq!(s.jobs[finish].release, Release::Sample(EOF));
    assert_eq!(s.jobs[finish].deadline_sample, EOF + 60_000);
    let backlog = ingests
        .iter()
        .copied()
        .find(|&j| s.jobs[j].release == Release::Sample(174_080));
    assert_eq!(s.jobs[requests[2]].deps, vec![states[2], backlog.unwrap()]);

    let a = harness::analyse(&l, &s, harness::dispatch_charge(false).unwrap()).unwrap();
    assert_eq!(a.periods.len(), 3);
    assert_eq!(a.compute.iter().sum::<u64>(), s.thread_ns);
    assert!(a.gates.horizon.pass);
    assert!(a.trace.iter().all(|t| t["start_ns"].as_f64().is_some()));

    // The events are their own expectation; a keyed emission is not S1a's to produce.
    let mut expected = actual.clone();
    expected.insert(
        3,
        json!({"seq": 0, "at_sample": 96_000, "event": {"emission": {"frames": 1}}}),
    );
    let (kept, excluded) = harness::s1a_expected(&expected);
    assert_eq!(excluded["emission"], 1);
    let l = load(&temp, "second", &kept);
    let again = harness::session(&l, false, false, 1 << 16, false, None).unwrap();
    assert_events_close(&l.expected, &again.events(EOF));
    let rows = harness::recorded(&l, &again, 1 << 16, None).unwrap();
    assert!(rows.verdicts[0].verdict.trials.count > 0);
    assert_eq!(again.verdicts[0].verdict.trials.count, 0);

    let rebuilt = harness::session(&l, true, false, 1 << 16, false, None).unwrap();
    assert_sessions_close(&s, &rebuilt);
    let rows = assert_isolated_close(&l, &s, None);
    assert_eq!(rows.len(), 3);
}

/// S1b §2.6: a yielding read keeps the unyielded run's bits in all three
/// modes at every grouping, and its steps are the segments the model replays.
#[test]
fn yielding_steps_keep_every_mode_and_feed_the_model() {
    let temp = Temp::new();
    let l = load(&temp, "yielding", &[]);
    // The first session builds the FFT plans the later ones find made.
    harness::session(&l, false, false, 1 << 16, false, None).unwrap();
    let s = harness::session(&l, false, false, 1 << 16, true, None).unwrap();
    let steps = |s: &harness::Session| s.calls[harness::Call::Step as usize];
    let uniform = |k| UnitPolicy::uniform("uniform", std::num::NonZeroU32::new(k).unwrap());
    for policy in [
        UnitPolicy::ONE_POLL,
        uniform(2),
        uniform(7),
        UnitPolicy::FIXED_KIND_K_V2,
    ] {
        let p = harness::session(&l, false, false, 1 << 18, false, Some(policy)).unwrap();
        assert_events_close(&s.events(EOF), &p.events(EOF));
        assert_eq!(p.counters, s.counters);
        assert!(steps(&p) > steps(&s));
        let rebuilt = harness::session(&l, true, false, 1 << 18, false, Some(policy)).unwrap();
        assert_sessions_close(&s, &rebuilt);
        assert_isolated_close(&l, &s, Some(policy));

        let a = harness::analyse(&l, &p, harness::dispatch_charge(false).unwrap()).unwrap();
        assert_eq!(a.compute.iter().sum::<u64>(), p.thread_ns);
        let segments: usize = p.jobs.iter().map(|j| j.segments.len()).sum();
        assert_eq!(a.schedule.executed.len(), segments);
        assert_eq!(segments, p.records.len());
        let cpu2 = harness::cpu2_json(&a, &p);
        assert_eq!(cpu2["verdict_tie_break"], "release");
        for tie in ["release", "ready-fifo"] {
            let b = &cpu2[tie]["b_ready_age_le_2ms"];
            assert_eq!(b["waits_over_2ms_by_kind"].as_object().unwrap().len(), 6);
            assert!(b["job_kind"].is_string(), "{b}");
        }
        assert_eq!(
            cpu2["release"]["a_segment_le_2ms"],
            cpu2["ready-fifo"]["a_segment_le_2ms"]
        );
    }
}

/// S1b §3.2: a bootstrap bounds each kind by its largest read's polls and
/// its largest whole step at k, and the run that measured them cannot use them.
#[test]
fn a_bootstrap_measures_each_kind_s_largest_read_and_step() {
    let temp = Temp::new();
    let l = load(&temp, "bootstrap", &[]);
    let policy = UnitPolicy::FIXED_KIND_K_V2;
    let bootstrap_input = hfmodem_s1::harness::load(&l.dir, &temp.0.join("data")).unwrap();
    let b = Bootstrap::measure(&bootstrap_input, policy, 2, json!({}), &mut || Ok(())).unwrap();
    // Cold, as the bootstrap's passes are: building an FFT plan takes polls.
    let cold = |rebuild| {
        hfmodem_engine::receive::spectral::FftCache.forget();
        harness::session(&l, rebuild, false, 1 << 18, false, Some(policy)).unwrap()
    };
    let (s, r) = (cold(false), cold(true));
    let mut measured = Vec::new();
    for kind in RxKind::ALL {
        let m = b.kinds[kind as usize];
        let polls: Vec<u64> = s
            .verdicts
            .iter()
            .filter(|v| v.kind == kind.name())
            .map(|v| v.verdict.counters.polls)
            .collect();
        // Two repeats of a shared and a rebuilt pass.
        assert_eq!(m.reads, 4 * polls.len() as u64, "{}", kind.name());
        let Some(&most) = polls.iter().max() else {
            continue;
        };
        // A rebuilt read refills its tones first, so it may poll more.
        let rebuilt = r
            .verdicts
            .iter()
            .filter(|v| v.kind == kind.name())
            .map(|v| v.verdict.counters.polls)
            .max()
            .unwrap();
        assert_eq!(m.polls_max, most.max(rebuilt), "{}", kind.name());
        // A step polls k times unless the read ends sooner.
        let k = u64::from(policy.k(kind).get());
        assert_eq!(m.step_polls_max, m.polls_max.min(k), "{}", kind.name());
        assert!(m.step_cpu_max_ns > 0);
        measured.push(kind.name());
    }
    assert_eq!(measured, ["rolling", "packet", "control"]);
    // Every step of two repeats of both passes.
    let steps = |s: &harness::Session| s.calls[harness::Call::Step as usize];
    let filed: u64 = b.kinds.iter().map(|m| m.steps).sum();
    assert_eq!(filed, 2 * (steps(&s) + steps(&r)));
    assert_eq!(b.provenance.policy_id, policy.id);
    assert_eq!(
        b.provenance.input_class,
        bounds::input_class(&l.fixture).unwrap()
    );
    let receipt = b.receipt();
    let rows = bounds::derive(&receipt).unwrap();
    assert_eq!(rows.len(), 3);
    let e = bounds::read(&bounds::encode(&rows), &receipt, &b.provenance).unwrap_err();
    assert!(e.contains("this run measured these bounds"), "{e}");
}

/// The input class follows the tape and every line that can change how
/// far a read runs: a clear of packet memory changes it, a U operation
/// does not.
#[test]
fn the_input_class_is_the_tape_and_its_semantic_history() {
    let temp = Temp::new();
    let class = |root: &str, script: &[ScriptLine]| {
        let (dir, data) = write(&temp, root, &[], script);
        bounds::input_class(&harness::load(&dir, &data).unwrap().fixture).unwrap()
    };
    let base = class("base", &script());
    assert!(base.starts_with("tape:"), "{base}");
    let renumbered = |mut lines: Vec<ScriptLine>| {
        for (i, l) in lines.iter_mut().enumerate() {
            l.seq = i as u64;
        }
        lines
    };
    let mut cleared = script();
    let at = cleared[1].at_sample;
    cleared.insert(
        1,
        ScriptLine {
            seq: 0,
            at_sample: at,
            op: Op::ClearMemory,
        },
    );
    assert_ne!(class("cleared", &renumbered(cleared)), base);
    let mut noted = script();
    noted.insert(
        1,
        ScriptLine {
            seq: 0,
            at_sample: at,
            op: Op::UOp {
                name: "deep_scan".into(),
                support: range(0, 128),
            },
        },
    );
    assert_eq!(class("noted", &renumbered(noted)), base);
    let mut moved = script();
    for l in &mut moved {
        if let Op::Request(r) = &mut l.op
            && r.id.ordinal() == 2
        {
            r.support = range(151_000, 175_000);
            r.valid = r.support;
        }
    }
    assert_ne!(class("moved", &moved), base);
}

#[test]
fn every_engine_call_is_a_metered_segment() {
    let temp = Temp::new();
    let l = load(&temp, "metered", &[]);
    let s = harness::session(&l, false, false, 1 << 16, false, None).unwrap();
    harness::check_metered(&s.records, &s.calls).unwrap();
    assert_eq!(s.calls.iter().sum::<u64>(), s.records.len() as u64);
    assert_eq!(s.calls[harness::Call::Ingest as usize], (EOF / 128) as u64);
    let mut unmetered = s.calls;
    unmetered[harness::Call::Step as usize] += 1;
    let e = harness::check_metered(&s.records, &unmetered).unwrap_err();
    assert!(e.contains("step"), "{e}");
    let mut dropped = s.records.clone();
    let i = dropped
        .iter()
        .position(|r| r.call == harness::Call::Release)
        .unwrap();
    dropped.remove(i);
    assert!(harness::check_metered(&dropped, &s.calls).is_err());
    assert!(harness::dispatch_charge(true).unwrap().0 > 0);
}

#[test]
fn spans_split_each_call_exactly() {
    let temp = Temp::new();
    let l = load(&temp, "spans", &[]);
    let s = harness::session(&l, false, true, 1 << 16, false, None).unwrap();
    let stages = s.stages.as_ref().unwrap();
    assert_eq!(stages.len(), s.records.len());
    for (r, st) in s.records.iter().zip(stages) {
        assert_eq!(st.iter().sum::<u64>(), u64::from(r.cpu_ns), "{:?}", r.call);
    }
}

#[test]
fn the_arena_and_scripts_refuse_what_s1a_cannot_run() {
    let temp = Temp::new();
    let l = load(&temp, "arena", &[]);
    let e = harness::session(&l, false, false, 100, false, None)
        .err()
        .unwrap();
    assert!(e.contains("segment arena full"), "{e}");
    let mut s = script();
    let n = s.len() as u64;
    s.push(ScriptLine {
        seq: n,
        at_sample: EOF,
        op: Op::HostNs(MonoNs(1)),
    });
    let (dir, data) = write(&temp, "faulted", &[], &s);
    let e = harness::load(&dir, &data).err().unwrap();
    assert!(e.contains("faults and host time"), "{e}");
}

#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn generated_fixtures_run_end_to_end() {
    let root = env::var_os("HFMODEM_S1_FIXTURES").expect("HFMODEM_S1_FIXTURES must be set");
    let data = env::var_os("HFMODEM_S1_DATA").expect("HFMODEM_S1_DATA must be set");
    let mut dirs: Vec<_> = fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty());
    for dir in dirs {
        // S1b fixtures share the root; this harness refuses them.
        let manifest: Value =
            serde_json::from_slice(&fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        if manifest["kind"] != "s1a" {
            let e = harness::load(&dir, Path::new(&data)).err().unwrap();
            assert!(e.contains("the S1a harness runs s1a fixtures"), "{e}");
            continue;
        }
        let l = harness::load(&dir, Path::new(&data)).unwrap();
        assert_eq!(l.fixture.manifest.raw["r5_exact"], false);
        let s = harness::session(&l, false, false, harness::SEGMENT_CAPACITY, false, None)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let rows = harness::recorded(&l, &s, harness::SEGMENT_CAPACITY, None)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        assert!(s.verdicts.iter().all(|v| v.verdict.trials.count == 0));
        assert_eq!(s.storage.trials, 0);
        let (expected, _) = harness::s1a_expected(&l.expected);
        let actual = rows.events(l.eof);
        assert_eq!(actual.len(), expected.len(), "{}", dir.display());
        assert_events_close(&expected, &actual);
        harness::analyse(&l, &s, (0, 0)).unwrap();
        // Grouping polls into steps changes no event and no count, polls
        // included, only the steps taken: at one poll a step, one per poll
        // beside the steps that waited for support.
        let steps = |s: &harness::Session| s.calls[harness::Call::Step as usize];
        let waited = steps(&s) - s.verdicts.len() as u64;
        // `s` built the FFT plans the later sessions find made.
        let s = harness::session(&l, false, false, harness::SEGMENT_CAPACITY, true, None).unwrap();
        for policy in [UnitPolicy::FIXED_KIND_K_V2, UnitPolicy::ONE_POLL] {
            let p = harness::session(
                &l,
                false,
                false,
                harness::SEGMENT_CAPACITY,
                false,
                Some(policy),
            )
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            assert_events_close(&s.events(l.eof), &p.events(l.eof));
            assert_eq!(p.counters, s.counters);
            assert!(steps(&p) > steps(&s));
            if policy == UnitPolicy::ONE_POLL {
                assert_eq!(steps(&p), p.counters.polls + waited);
            } else {
                let grouped = harness::recorded(&l, &p, harness::SEGMENT_CAPACITY, Some(policy))
                    .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
                assert_events_close(&actual, &grouped.events(l.eof));
                // The yielding rebuilt and isolated modes keep the unyielded shared bits.
                let r = harness::session(
                    &l,
                    true,
                    false,
                    harness::SEGMENT_CAPACITY,
                    false,
                    Some(policy),
                )
                .unwrap();
                assert_sessions_close(&s, &r);
                assert_isolated_close(&l, &s, Some(policy));
            }
        }
    }
}
