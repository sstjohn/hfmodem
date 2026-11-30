// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! `hfmodem-s1a --fixture <dir> --data <root> --mode shared|rebuilt|isolated
//! [--spans] [--unit-policy unlimited|one-poll-v1|fixed-kind-k-v2] --out <receipt.json>`
//! (S1 design §5), stepping reads by the frozen per-kind policy unless told
//! otherwise (S1b §2.6), `hfmodem-s1a compare --registry <file> --expected <fixture dir>
//! --actual <events.jsonl>`, and `hfmodem-s1a units`, the unit inventory (S1b §2.3).
//! The bootstrap for remaining-work bounds is `hfmodem-s1b bounds` (S1b §8).
//!
//! Every receipt is development evidence: a trunk workload on the r5 tapes,
//! never an r5 or R16 verdict.

use std::{
    collections::BTreeSet,
    env, fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use hfmodem_engine::{
    boundary::{RxKind, RxStatus},
    p1::UnitPolicy,
    receive::spectral::FftCache,
};
use hfmodem_s1::{
    compare,
    digest::to_hex,
    fixture::Op,
    harness::{self, Loaded, Mode, Options, Session},
    meter,
    model::{self, TieBreak},
    outputs,
    provenance::{build, caps, platform},
    sites,
    units::{self, Units},
};
use serde_json::{Value, json};

#[global_allocator]
static ALLOCATOR: meter::Counting = meter::Counting;

const LIMIT_CPU_S: f64 = 0.95;
const PERIOD_S: f64 = 1.25;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("compare") => return compare_cli(&args[1..]),
        Some("units") => {
            return match units_cli(&args[1..]) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("hfmodem-s1a units: {e}");
                    ExitCode::from(2)
                }
            };
        }
        Some("allocations") => {
            return match allocations_cli(&args[1..]) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("hfmodem-s1a allocations: {e}");
                    ExitCode::from(2)
                }
            };
        }
        _ => {}
    }
    match options(&args).and_then(|o| run(&o)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("hfmodem-s1a: {e}");
            ExitCode::from(2)
        }
    }
}

fn flags<'a>(
    args: &'a [String],
    known: &[&str],
    switches: &[&str],
) -> Result<Vec<(&'a str, Option<&'a str>)>, String> {
    let mut out = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if switches.contains(&a.as_str()) {
            out.push((a.as_str(), None));
        } else if known.contains(&a.as_str()) {
            let v = it.next().ok_or(format!("{a} needs a value"))?;
            out.push((a.as_str(), Some(v.as_str())));
        } else {
            return Err(format!("unknown argument {a}"));
        }
    }
    Ok(out)
}

/// Mirrors `perf/s1_compare.py`: one JSON line, exit 0 (match), 1 (mismatches) or 2 (error).
fn compare_cli(args: &[String]) -> ExitCode {
    let parsed = flags(args, &["--registry", "--expected", "--actual"], &[]);
    let get = |k: &str| {
        parsed
            .as_ref()
            .ok()
            .and_then(|p| p.iter().find(|(f, _)| *f == k).and_then(|(_, v)| *v))
    };
    let (Some(registry), Some(expected), Some(actual)) =
        (get("--registry"), get("--expected"), get("--actual"))
    else {
        eprintln!("usage: hfmodem-s1a compare --registry <file> --expected <dir> --actual <file>");
        return ExitCode::from(2);
    };
    let expected = Path::new(expected);
    let result = (|| {
        let events = compare::read_lines(expected.join("events.jsonl"))?;
        let actual = compare::read_lines(actual)?;
        let witnesses = compare::read_lines(expected.join("witness.jsonl"))?;
        let registry = compare::load_registry(registry)?;
        compare::compare(&events, &actual, &witnesses, &registry)
    })();
    let (code, line) = match result {
        Ok(m) => (
            u8::from(!m.is_empty()),
            json!({"mismatches": m.iter().map(compare::Mismatch::to_json).collect::<Vec<_>>()}),
        ),
        Err(e) => (2, json!({"error": e.to_json()})),
    };
    println!("{line}");
    ExitCode::from(code)
}

fn policy(id: &str) -> Result<Option<UnitPolicy>, String> {
    if id == "unlimited" {
        return Ok(None);
    }
    UnitPolicy::named(id)
        .map(Some)
        .ok_or(format!("unknown unit policy {id}"))
}

fn policy_json(p: Option<UnitPolicy>) -> Value {
    p.map_or(json!({"id": "unlimited"}), |p| {
        json!({
            "id": p.id,
            "units_per_step": RxKind::ALL.iter().map(|&k| (k.name().to_string(), json!(p.k(k).get())))
                .collect::<serde_json::Map<_, _>>(),
        })
    })
}

/// Runs a pass with this thread's FFT plans and tables forgotten, so cold
/// costs recur in every repeat, on the harness's one thread.
fn cold<T>(pass: impl FnOnce() -> T) -> T {
    FftCache.forget();
    pass()
}

/// `hfmodem-s1a units --fixture <dir>... --data <root> --repeat <n> --out <file>`:
/// every poll of every read at one poll per step, shared, rebuilt and
/// recording trials; whole steps under each fixed policy; cancel and reset
/// with a read in flight. Each pass runs cold, its FFT plans forgotten. Maxima over
/// the fixtures and repeats (S1b design §2.3).
fn units_cli(args: &[String]) -> Result<(), String> {
    let parsed = flags(args, &["--fixture", "--data", "--repeat", "--out"], &[])?;
    let get = |k: &str| parsed.iter().find(|(f, _)| *f == k).and_then(|(_, v)| *v);
    let need = |k: &str| get(k).ok_or(format!("{k} is required"));
    let repeat: u32 = get("--repeat")
        .map_or(Ok(1), str::parse)
        .map_err(|_| "bad --repeat")?;
    let caps = caps()?;
    let data = Path::new(need("--data")?);
    let fixtures = parsed
        .iter()
        .filter(|(f, _)| *f == "--fixture")
        .map(|(_, d)| harness::load(Path::new(d.unwrap()), data))
        .collect::<Result<Vec<_>, _>>()?;
    if fixtures.is_empty() {
        return Err("--fixture is required".into());
    }
    let dispatch = harness::dispatch_charge(false)?;
    let one = Some(UnitPolicy::ONE_POLL);
    // Per repeat: production, trial recording, cleanup, then each fixed policy.
    let mut repeats: Vec<Vec<Units>> = Vec::new();
    for _ in 0..repeat {
        let (mut production, mut trials, mut cleanup) = Default::default();
        let mut fixed = vec![Units::default(); UnitPolicy::FIXED.len()];
        for l in &fixtures {
            cold(|| harness::inventory(l, false, false, one, &mut production))?;
            cold(|| harness::inventory(l, true, false, one, &mut production))?;
            cold(|| harness::inventory(l, false, true, one, &mut trials))?;
            for (p, units) in UnitPolicy::FIXED.into_iter().zip(&mut fixed) {
                cold(|| harness::inventory(l, false, false, Some(p), &mut *units))?;
                cold(|| harness::inventory(l, true, false, Some(p), &mut *units))?;
            }
            cold(|| {
                let reference =
                    harness::session(l, false, false, harness::SEGMENT_CAPACITY, true, None)?;
                harness::cleanup(l, &reference, &mut cleanup)
            })?;
        }
        repeats.push(
            [production, trials, cleanup]
                .into_iter()
                .chain(fixed)
                .collect(),
        );
    }
    let over = |i: usize| Units::over(&repeats.iter().map(|r| r[i].clone()).collect::<Vec<_>>());
    let (production, trials, cleanup) = (over(0), over(1), over(2));
    let fixed: Vec<Units> = (0..UnitPolicy::FIXED.len()).map(|i| over(3 + i)).collect();
    let margin = |k: u64, max: &units::Max| {
        json!({"max": 2_000_000 - (k * max.cpu_ns + dispatch.0) as i64,
            "recurring": 2_000_000 - (k * max.recurring_ns + dispatch.0) as i64})
    };
    let kinds: serde_json::Map<_, _> = RxKind::ALL
        .iter()
        .filter_map(|k| {
            let (key, row) = production.largest(k.name(), |m| m.cpu_ns)?;
            let (recurring, steady) = production.largest(k.name(), |m| m.recurring_ns)?;
            let policies: serde_json::Map<_, _> = UnitPolicy::FIXED
                .iter()
                .zip(&fixed)
                .map(|(p, units)| {
                    let k_ = u64::from(p.k(*k).get());
                    let step = units.steps.get(k.name());
                    (p.id.to_string(), json!({
                        "k": k_,
                        "margin_ns": {"max": margin(k_, &row.max)["max"], "recurring": margin(k_, &steady.max)["recurring"]},
                        "whole_steps": step.map(|m| json!({"n": m.n, "cpu_max_ns": m.cpu_ns,
                            "cpu_recurring_ns": m.recurring_ns, "polls_max": m.polls, "margin_ns": margin(1, m)})),
                    }))
                })
                .collect();
            Some((k.name().to_string(), json!({
                "largest": {"checkpoint": key.end, "worst_from": row.worst_from,
                    "cpu_max_ns": row.max.cpu_ns, "wall_max_ns": row.max.wall_ns, "n": row.max.n},
                "largest_recurring": {"checkpoint": recurring.end,
                    "cpu_recurring_ns": steady.max.recurring_ns, "cpu_max_ns": steady.max.cpu_ns},
                "units": production.units.iter().filter(|(q, _)| q.kind == k.name()).map(|(_, r)| r.max.n).sum::<u64>(),
                "checkpoints": production.units.keys().filter(|q| q.kind == k.name()).count(),
                "policies": policies,
                "trials_largest": trials.largest(k.name(), |m| m.cpu_ns).map(|(q, r)| json!({
                    "checkpoint": q.end, "cpu_max_ns": r.max.cpu_ns, "cpu_recurring_ns": r.max.recurring_ns})),
            })))
        })
        .collect();
    let out = json!({
        "schema": "hfmodem-s1b-unit-inventory-v1",
        "evidence_class": "development",
        "labels": labels(&fixtures[0]),
        "fixtures": fixtures.iter().map(|l| to_hex(&l.fixture.id)).collect::<Vec<_>>(),
        "build": build(),
        "platform": platform(caps, meter::threads(), meter::threads()),
        "repeat": repeat,
        "passes": "cold",
        "dispatch": {"p99_9_ns": dispatch.0, "max_ns": dispatch.1},
        "kinds": kinds,
        "calls": production.calls_json(),
        "cleanup": cleanup.calls_json(),
        "units": production.rows_json(),
        "trial_units": trials.rows_json(),
    });
    let path = need("--out")?;
    let mut bytes = serde_json::to_vec_pretty(&out).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))
}

/// `hfmodem-s1a allocations --fixture <dir>... --data <root> [--unit-policy <id>]
/// [--sites] --out <file>`: the engine's allocations in each metered call of a
/// shared and a rebuilt pass, by call and kind, and with `--sites` where each
/// was made and freed (S1b design §2.3, B3a). Sites need a build with line tables.
fn allocations_cli(args: &[String]) -> Result<(), String> {
    let parsed = flags(
        args,
        &["--fixture", "--data", "--unit-policy", "--out"],
        &["--sites"],
    )?;
    let get = |k: &str| parsed.iter().find(|(f, _)| *f == k).and_then(|(_, v)| *v);
    let need = |k: &str| get(k).ok_or(format!("{k} is required"));
    let caps = caps()?;
    let policy = get("--unit-policy").map_or(Ok(Some(UnitPolicy::FIXED[0])), policy)?;
    let traced = parsed.iter().any(|(f, _)| *f == "--sites");
    let data = Path::new(need("--data")?);
    let (mut passes, mut fixtures) = (serde_json::Map::new(), Vec::new());
    let mut inventory = sites::Inventory::default();
    for (_, dir) in parsed.iter().filter(|(f, _)| *f == "--fixture") {
        let l = harness::load(Path::new(dir.unwrap()), data)?;
        fixtures.push(json!({"role": harness::role(&l), "id": to_hex(&l.fixture.id)}));
        for (mode, rebuild) in [("shared", false), ("rebuilt", true)] {
            // Each pass starts cold, as a fresh receiver's thread does.
            FftCache.forget();
            meter::trace(traced.then_some(sites::site_of as fn(&str) -> String));
            let s = harness::session(&l, rebuild, false, harness::SEGMENT_CAPACITY, false, policy);
            let found = meter::trace(None);
            let s = s?;
            inventory.add(found, &s);
            let pass = format!("{}/{mode}", harness::role(&l));
            passes.insert(pass, sites::tally_json(&sites::tally(&s)));
        }
    }
    let mut out = json!({
        "schema": "hfmodem-s1b-allocation-inventory-v1",
        "evidence_class": "development",
        "build": build(),
        "platform": platform(caps, meter::threads(), meter::threads()),
        "unit_policy": policy_json(policy),
        "fixtures": fixtures,
        "passes": passes,
    });
    if traced {
        out["sites"] = inventory.json();
    }
    let path = need("--out")?;
    let mut bytes = serde_json::to_vec_pretty(&out).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))
}

fn options(args: &[String]) -> Result<(Options, PathBuf), String> {
    let parsed = flags(
        args,
        &[
            "--fixture",
            "--data",
            "--mode",
            "--out",
            "--segment-capacity",
            "--asset-id",
            "--receipt-owner",
            "--unit-policy",
        ],
        &["--spans", "--trace"],
    )?;
    let get = |k: &str| parsed.iter().find(|(f, _)| *f == k).and_then(|(_, v)| *v);
    let has = |k: &str| parsed.iter().any(|(f, _)| *f == k);
    if has("--asset-id") || has("--receipt-owner") {
        return Err(
            "no R16 asset ID or receipt owner is assigned (S0 §19 question 1); \
                    every receipt is development evidence"
                .into(),
        );
    }
    if has("--trace") {
        return Err(
            "--trace writes the engine's trial rows to a file, which is not built yet".into(),
        );
    }
    let need = |k: &str| get(k).ok_or(format!("{k} is required"));
    let mode = match need("--mode")? {
        "shared" => Mode::Shared,
        "rebuilt" => Mode::Rebuilt,
        "isolated" => Mode::Isolated,
        m => return Err(format!("unknown mode {m}")),
    };
    let segment_capacity = get("--segment-capacity")
        .map(|v| v.parse().map_err(|_| format!("bad --segment-capacity {v}")))
        .transpose()?
        .unwrap_or(harness::SEGMENT_CAPACITY);
    Ok((
        Options {
            fixture: need("--fixture")?.into(),
            data: need("--data")?.into(),
            mode,
            spans: has("--spans"),
            segment_capacity,
            policy: get("--unit-policy").map_or(Ok(Some(UnitPolicy::FIXED[0])), policy)?,
        },
        need("--out")?.into(),
    ))
}

/// Development unless the host is an R16 with an operator-assigned asset ID
/// and receipt owner and the build is the admitted target; the owners are not
/// assigned, so every receipt is development evidence (§5.5).
fn evidence(platform: &Value) -> Value {
    let r16 = platform["machine"] == "armv7l"
        && platform["online_cpus"] == 4
        && platform["cpu_model"]
            .as_str()
            .is_some_and(|m| m.contains("Cortex-A7"))
        && platform["frequency_khz"] == 1_008_000;
    let mut why = vec!["no operator-assigned R16 asset ID or receipt owner (S0 §19 question 1)"];
    if !r16 {
        why.push("the host is not an R16 (armv7l, four Cortex-A7 at 1.008 GHz)");
    }
    json!({
        "evidence_class": "development",
        "status": "measured",
        "acceptance": "not-an-R16-receipt",
        "why": why,
    })
}

fn labels(l: &Loaded) -> Value {
    let m = &l.fixture.manifest.raw;
    json!({
        "numbers": "development numbers",
        "workload": m["labels"]["workload"],
        "r5_exact": m["r5_exact"],
        "claim": "a trunk workload on the r5 tapes; not an r5 verdict and not an R16 receipt",
    })
}

fn fixture_json(l: &Loaded) -> Value {
    let m = &l.fixture.manifest;
    json!({
        "id": to_hex(&l.fixture.id),
        "dir": l.dir,
        "files": m.files.iter().map(|f| json!({"name": f.name, "digest": to_hex(&f.digest), "bytes": f.bytes})).collect::<Vec<_>>(),
        "data": m.data.iter().map(|d| json!({"name": d.name, "digest": to_hex(&d.digest), "bytes": d.bytes, "format": d.format})).collect::<Vec<_>>(),
        "capture": m.capture,
        "comparators_digest": to_hex(&m.comparators.digest),
        "horizon_sample": m.horizon_sample,
        "eof_sample": l.eof,
        "limits": {
            "history_samples": m.limits.history_samples,
            "tone_history_samples": m.limits.tone_history_samples,
            "hann_cache_blocks": m.limits.hann_cache_blocks,
        },
        "r5_exact": m.raw["r5_exact"],
        "unresolved": m.raw["unresolved"],
    })
}

fn storage(s: &Session) -> Value {
    let st = s.storage;
    json!({
        "history_bytes": st.history, "tones_bytes": st.tones, "side_bytes": st.side,
        "read_core_bytes": st.read_core,
        "hann_bytes": st.hann, "hann_index_bytes": st.hann_index, "trials_bytes": st.trials,
        "pool_bytes": st.pool, "versions_bytes": st.versions,
        "driver_bytes": st.driver,
    })
}

fn bits(
    s: &Session,
) -> Vec<(
    hfmodem_engine::boundary::RequestId,
    hfmodem_engine::boundary::Digest,
)> {
    s.verdicts
        .iter()
        .map(|v| (v.verdict.id, v.verdict.bits_digest))
        .collect()
}

/// What the engine served: a request without an engine verdict would have
/// fallen back to Python, one not complete lost coverage, and a requested kind
/// with no complete verdict went unserved.
fn served(l: &Loaded, s: &Session) -> Value {
    let requested: Vec<&str> = l
        .fixture
        .script
        .iter()
        .filter_map(|line| match &line.op {
            Op::Request(r) => Some(outputs::params_kind(&r.params)),
            _ => None,
        })
        .collect();
    let complete: BTreeSet<&str> = s
        .verdicts
        .iter()
        .filter(|v| v.verdict.status == RxStatus::Complete)
        .map(|v| v.kind)
        .collect();
    let incomplete = s
        .verdicts
        .iter()
        .filter(|v| matches!(v.verdict.status, RxStatus::Incomplete { .. }))
        .count();
    let stale = s
        .verdicts
        .iter()
        .filter(|v| v.verdict.status == RxStatus::Stale)
        .count();
    let unserved: BTreeSet<&str> = requested
        .iter()
        .copied()
        .filter(|k| !complete.contains(k))
        .collect();
    let fallbacks = requested.len() - s.verdicts.len();
    json!({
        "requests": requested.len(),
        "engine_verdicts": s.verdicts.len(),
        "python_fallbacks": fallbacks,
        "coverage_lost": incomplete,
        "stale": stale,
        "unserved_kinds": unserved,
        "complete": fallbacks == 0 && incomplete == 0 && stale == 0 && unserved.is_empty(),
    })
}

/// The session's measurement: periods, the CPU2 gates and the S1a compute
/// verdict, printed development-only whatever it says.
fn measured(
    l: &Loaded,
    s: &Session,
    dispatch: (u64, u64),
    receipt: &mut Value,
) -> Result<String, String> {
    let a = harness::analyse(l, s, dispatch)?;
    let worst_s = a.compute[a.worst_period] as f64 / 1e9;
    let c = &s.counters;
    let served = served(l, s);
    let complete = c.precision_recomputes == 0 && served["complete"] == true;
    let pass = worst_s <= LIMIT_CPU_S && a.gates.pass() && complete;
    receipt["cold"] = json!({"construct_ns": s.construct_ns});
    receipt["dispatch"] =
        json!({"p99_9_ns": dispatch.0, "max_ns": dispatch.1, "samples": harness::DISPATCH_SAMPLES});
    receipt["thread_cpu_ns"] = json!(s.thread_ns);
    receipt["process_cpu_ns"] = json!(s.process_ns);
    receipt["periods"] = json!(a.periods);
    receipt["worst_period"] =
        json!({"period": a.worst_period, "compute_cpu_s": worst_s, "trace": a.trace});
    receipt["utilisation"] =
        json!({"one_core": worst_s / PERIOD_S, "four_cores": worst_s / (4.0 * PERIOD_S)});
    receipt["cpu2"] = harness::cpu2_json(&a, s);
    receipt["final_support_residual"] = a.residual;
    receipt["counters"] = harness::counters_json(c);
    receipt["storage"] = storage(s);
    receipt["u_ops"] = json!(s.u_ops);
    receipt["checks"] = json!({
        "engine_calls_metered": harness::calls_json(&s.calls),
        "precision_recomputes": c.precision_recomputes,
        "served": served,
    });
    receipt["s1a"] = json!({
        "printed": "development-only",
        "compute": if pass { "pass" } else { "fail" },
        "compute_worst_cpu_s": worst_s,
        "limit_cpu_s": LIMIT_CPU_S,
        "gates_pass": a.gates.pass(),
        "cpu2_tie_break": a.schedule.tie_break.name(),
        "gate_b_definition": "every ready age at most 2 ms; equal deadlines by original release (S1 §5.3)",
        "r5_claim": "incomplete: the fixture is a trunk workload on the r5 tapes (r5_exact false)",
        "full_admission": "deferred: compute_worst + R_res needs bounds only S1b and later supply",
    });
    let held = |pass: bool| if pass { "hold" } else { "fail" };
    Ok(format!(
        "compute {} (development-only): worst period {} {:.6} CPU-s of {LIMIT_CPU_S}; gates a-e {} \
         (ties by {}; by {}: {}, worst ready age {:.3} ms); dispatch p99.9 {} ns",
        if pass { "pass" } else { "fail" },
        a.worst_period,
        worst_s,
        held(a.gates.pass()),
        a.schedule.tie_break.name(),
        TieBreak::ReadyFifo.name(),
        held(a.ready_fifo.pass()),
        model::ns(a.ready_fifo.ready_age.worst) / 1e6,
        dispatch.0,
    ))
}

fn run((o, out): &(Options, PathBuf)) -> Result<(), String> {
    let caps = caps()?;
    let threads_start = meter::threads();
    if threads_start != Some(1) {
        return Err(format!(
            "{threads_start:?} threads at start; the harness runs on one"
        ));
    }
    let l = harness::load(&o.fixture, &o.data)?;
    let dispatch = harness::dispatch_charge(o.spans)?;
    let mut receipt = json!({
        "schema": "hfmodem-s1a-receipt-v1",
        "labels": labels(&l),
        "mode": o.mode.name(),
        "unit_policy": policy_json(o.policy),
        "spans": o.spans,
        "fixture": fixture_json(&l),
        "build": build(),
    });
    let (summary, threads_end, events) = match o.mode {
        Mode::Shared => {
            let s = harness::session(&l, false, o.spans, o.segment_capacity, false, o.policy)?;
            let summary = measured(&l, &s, dispatch, &mut receipt)?;
            let rows = harness::recorded(&l, &s, o.segment_capacity, o.policy)?;
            receipt["passes"] = json!({
                "compute": "metered: trial recording off, as production serves",
                "comparison": "unreported: a second shared pass recording trial rows; its outputs \
                               equal the metered pass's apart from the trial fields",
            });
            let (expected, excluded) = harness::s1a_expected(&l.expected);
            let actual = rows.events(l.eof);
            let m = compare::compare(&expected, &actual, &l.witnesses, &l.registry)
                .map_err(|e| format!("comparison: {e}"))?;
            receipt["comparison"] = json!({
                "expected_events": expected.len(),
                "actual_events": actual.len(),
                "excluded_expected_tags": excluded,
                "mismatch_count": m.len(),
                "mismatches": m.iter().take(200).map(compare::Mismatch::to_json).collect::<Vec<_>>(),
                "equivalence": if m.is_empty() { "match" } else { "recorded failure (does not alter the compute verdict)" },
            });
            let summary = format!("{summary}; {} comparison mismatches", m.len());
            (summary, s.threads_end, Some(actual))
        }
        Mode::Rebuilt => {
            let shared = harness::session(&l, false, false, o.segment_capacity, false, None)?;
            let s = harness::session(&l, true, o.spans, o.segment_capacity, false, o.policy)?;
            let summary = measured(&l, &s, dispatch, &mut receipt)?;
            receipt["passes"] = json!({
                "compute": "metered: the rebuilt pass, trial recording off, as production serves",
                "matched": "unreported: a shared pass, trial recording off",
            });
            receipt["matched"] = harness::bits_against(&shared, &bits(&s));
            (summary, s.threads_end, Some(s.events(l.eof)))
        }
        Mode::Isolated => {
            let shared = harness::session(&l, false, false, o.segment_capacity, true, None)?;
            let (rows, cold, warm) = harness::isolated(&l, &shared, o.policy)?;
            receipt["isolated"] = json!(rows);
            receipt["passes"] = json!({
                "isolated": "metered: each request cold and warm, trial recording off, as \
                             production serves",
                "matched": "unreported: a shared pass, trial recording off",
            });
            receipt["matched"] = json!({
                "cold": harness::bits_against(&shared, &cold),
                "warm": harness::bits_against(&shared, &warm),
            });
            receipt["s1a"] =
                json!({"printed": "development-only", "compute": "not judged in isolated mode"});
            let summary = format!("isolated: {} requests run cold and warm", rows.len());
            (summary, meter::threads(), None)
        }
    };
    if threads_end != Some(1) {
        return Err(format!(
            "{threads_end:?} threads at end; the harness runs on one"
        ));
    }
    let platform = platform(caps, threads_start, threads_end);
    receipt["evidence"] = evidence(&platform);
    receipt["platform"] = platform;
    let mut bytes = serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    fs::write(out, bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    if let Some(events) = events {
        let mut lines = Vec::new();
        for e in &events {
            lines.extend(
                hfmodem_s1::fixture::canonical(e)
                    .map_err(|e| format!("{e:?}"))?
                    .bytes(),
            );
            lines.push(b'\n');
        }
        let path = out.with_extension("events.jsonl");
        fs::write(&path, lines).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    println!(
        "{} {} on {}: {summary}. Development numbers; trunk workload on r5 tapes (r5_exact {}); \
         not an r5 verdict.",
        o.mode.name(),
        to_hex(&l.fixture.id),
        env::consts::OS,
        l.fixture.manifest.raw["r5_exact"],
    );
    Ok(())
}
