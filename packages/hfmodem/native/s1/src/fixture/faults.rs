// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! S1b fault cases (S1b design §4.1, schemas §4.1): a gap/delay script applied to
//! a clean fixture. The reader classifies the script against the clean episode
//! itself, then holds the fault case to that episode: the same capture, script,
//! requests and owed rows, and a default-only continuation from the first row a
//! fault reaches.
use std::collections::{BTreeMap, BTreeSet};

use hfmodem_engine::boundary::*;
use serde_json::{Value, json};

use super::{
    Fixture, Kind, Op, Read, Result, ScriptLine, canonical, id, lines, opportunity,
    s1b::{Classification, FaultAction, FaultRow, GateStatus, Ledger},
};
use crate::digest::{sha256, to_hex};

pub const CLASSIFICATION: &str = "s1b-fault-classification-v1";
pub const CLASSIFICATION_FILE: &str = "fault_classification.json";

/// What the reader's replay found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultClassification {
    pub regime: &'static str,
    /// The first owed row a fault reaches.
    pub divergence: Option<OpportunityId>,
    /// The owed rows each fault reaches, by fault ID.
    pub reached: BTreeMap<u32, BTreeSet<OpportunityId>>,
    /// Every owed row after the divergence.
    pub default_only: Vec<OpportunityId>,
}

/// A request line as the replay saw it.
struct Delivery {
    cutoff: i64,
    /// Each delayed block delivered before the request line, with when.
    delayed: Vec<(u32, i64)>,
    available: i64,
    gap: BTreeSet<u32>,
    memory: BTreeSet<u32>,
}

/// The classification of `faults` against the clean episode's script and ledger:
/// for each owed row that requires a verdict, that verdict's T = min(map(cutoff),
/// S), when the capture behind its request line is delivered, and each fault
/// that reaches it, by a gap in its support (`gap`), by a gap in an earlier packet
/// read since packet memory last cleared (`memory`), or by delivery at or after T
/// (`late`). Capture arrives in block order, so a delayed block holds back those
/// behind it. A gap loses whole clean blocks and keeps nominal coordinates.
pub fn classify(
    script: &[ScriptLine],
    ledger: &Ledger,
    faults: &[FaultRow],
    capture: &SampleMap,
    clean_id: Digest,
) -> Result<(Value, FaultClassification)> {
    let r = Read {
        file: "fault_script",
    };
    let at = |s: i64| {
        capture
            .edge_to_ns(s)
            .map(|n| n.0)
            .map_err(|_| r.bad(&format!("sample {s} lies outside the capture map")))
    };
    let mut blocks = Vec::new();
    for l in script {
        if let Op::Block { frames } = l.op {
            let begin = blocks.last().map_or(0, |&(_, e)| e);
            blocks.push((begin, begin + i64::from(frames)));
        }
    }
    let (mut ids, mut lost, mut held) = (BTreeSet::new(), Vec::new(), BTreeMap::new());
    for f in faults {
        if !ids.insert(f.fault_id) {
            return Err(r.bad("fault ids repeat"));
        }
        let &(begin, end) = blocks
            .get(f.source_block_seq as usize)
            .ok_or_else(|| r.bad("a fault names no clean capture block"))?;
        match f.action {
            FaultAction::Gap(Gap::Known(n)) => {
                if f.samples.begin() != begin
                    || !blocks.iter().any(|&(_, e)| e == f.samples.end())
                    || n != f.samples.len()
                    || n == 0
                {
                    return Err(r.bad(
                        "a gap loses whole clean blocks from its source block and counts them",
                    ));
                }
                lost.push((f.fault_id, f.samples));
            }
            FaultAction::Gap(_) => {
                return Err(r.bad("a fault case keeps nominal coordinates, so its gaps are known"));
            }
            FaultAction::Delay { ns } => {
                if (f.samples.begin(), f.samples.end()) != (begin, end)
                    || ns == 0
                    || held.insert(f.source_block_seq, (f.fault_id, ns)).is_some()
                {
                    return Err(r.bad("a delay holds back one clean block, once"));
                }
            }
        }
    }
    let gone = |(b, e): (i64, i64)| lost.iter().any(|(_, x)| x.begin() <= b && e <= x.end());
    if held.keys().any(|&s| gone(blocks[s as usize])) {
        return Err(r.bad("a delay on a block a gap loses"));
    }

    let (mut reads, mut delayed, mut chain) = (BTreeMap::new(), Vec::new(), BTreeSet::new());
    let (mut ready, mut seq) = (0i64, 0usize);
    for l in script {
        match &l.op {
            Op::Block { .. } => {
                if !gone(blocks[seq]) {
                    let held = held.get(&(seq as u64));
                    let when = at(blocks[seq].1)?
                        .checked_add_unsigned(held.map_or(0, |h| h.1))
                        .ok_or_else(|| r.bad("delivery overflows"))?;
                    ready = ready.max(when);
                    if let Some(&(fault, _)) = held {
                        delayed.push((fault, when));
                    }
                }
                seq += 1;
            }
            Op::Reset { .. } | Op::ClearMemory => chain.clear(),
            Op::Request(q) => {
                let gap: BTreeSet<u32> = lost
                    .iter()
                    .filter(|(_, x)| x.intersects(&q.support))
                    .map(|&(f, _)| f)
                    .collect();
                let packet = q.params.kind() == RxKind::Packet;
                let memory = if packet {
                    chain.clone()
                } else {
                    BTreeSet::new()
                };
                if packet {
                    chain.extend(gap.iter().chain(&memory).copied());
                }
                reads.insert(
                    q.id,
                    Delivery {
                        cutoff: q.cutoff_sample,
                        delayed: delayed.clone(),
                        available: ready.max(at(l.at_sample)?),
                        gap,
                        memory,
                    },
                );
            }
            _ => {}
        }
    }

    let mut out = FaultClassification {
        regime: regime(faults)?,
        divergence: None,
        reached: BTreeMap::new(),
        default_only: Vec::new(),
    };
    let mut rows = Vec::new();
    for o in &ledger.opportunities {
        if o.classification != Classification::ProtocolOwed {
            continue;
        }
        if out.divergence.is_some() {
            out.default_only.push(o.opportunity_id);
        }
        if o.required_requests.is_empty() {
            continue;
        }
        let s = ledger.geometry[&o.geometry_id.expect("an owed row has geometry")].s_ns;
        let (mut requests, mut causes) = (Vec::new(), BTreeSet::new());
        for q in &o.required_requests {
            let d = reads
                .get(q)
                .ok_or_else(|| r.bad("a required request has no script line"))?;
            let t = at(d.cutoff)?.min(s);
            let late: BTreeSet<u32> = d
                .delayed
                .iter()
                .filter(|&&(_, when)| when >= t)
                .map(|&(f, _)| f)
                .collect();
            if d.available >= t && late.is_empty() {
                return Err(r.bad(&format!(
                    "request {q:?} is delivered after its T in the clean episode"
                )));
            }
            causes.extend(d.gap.iter().map(|&f| (f, "gap")));
            causes.extend(d.memory.iter().map(|&f| (f, "memory")));
            causes.extend(late.iter().map(|&f| (f, "late")));
            requests.push(json!({"id": id(*q), "t_ns": t, "available_ns": d.available}));
        }
        for &(f, _) in &causes {
            out.reached.entry(f).or_default().insert(o.opportunity_id);
        }
        if !causes.is_empty() && out.divergence.is_none() {
            out.divergence = Some(o.opportunity_id);
        }
        rows.push(json!({
            "opportunity_id": opportunity(o.opportunity_id),
            "requests": requests,
            "causes": causes.iter().map(|(f, c)| json!({"fault_id": f, "cause": c})).collect::<Vec<_>>(),
        }));
    }
    let record = json!({
        "version": CLASSIFICATION,
        "clean_fixture_id": to_hex(&clean_id),
        "rows": rows,
        "divergence": out.divergence.map(opportunity),
        "default_only": out.default_only.iter().map(|&o| opportunity(o)).collect::<Vec<_>>(),
    });
    Ok((record, out))
}

/// One regime per fault case, as the campaign counts them (S1b design §4.3).
fn regime(faults: &[FaultRow]) -> Result<&'static str> {
    let gaps = faults
        .iter()
        .filter(|f| matches!(f.action, FaultAction::Gap(_)))
        .count();
    match (gaps, faults.len()) {
        (_, 0) => Err(Read {
            file: "fault_script",
        }
        .bad("a fault case scripts a fault")),
        (g, n) if g == n => Ok("gapped"),
        (0, _) => Ok("late"),
        _ => Err(Read {
            file: "fault_script",
        }
        .bad("a fault case is gapped or late, not both")),
    }
}

/// Manifest fields a fault case sets for itself; every other one is its clean
/// fixture's.
const OWN: [&str; 10] = [
    "files",
    "data",
    "fault_script",
    "expected_failures",
    "opportunity_counts",
    "output_lifetimes",
    "capacities",
    "independent_checks",
    "unknown",
    "unresolved",
];

/// The fault case `f` against its clean fixture: the replayed classification
/// matches the one it carries, its clean ledger rows are preserved, and its
/// plans are the clean ones up to the divergence and default-only after it.
pub fn against_clean(f: &Fixture, clean: &Fixture) -> Result<FaultClassification> {
    let r = Read {
        file: "manifest.json",
    };
    let s = f.s1b.as_ref().expect("a version-2 fixture");
    let script = s.fault_script.as_ref().expect("a fault case");
    let c = clean
        .s1b
        .as_ref()
        .filter(|c| clean.manifest.kind == Kind::S1b && c.fault_script.is_none())
        .ok_or_else(|| r.bad("a fault case applies to a clean S1b fixture"))?;
    if clean.id != script.clean_fixture_id {
        return Err(r.bad("clean_fixture_id"));
    }
    for n in [
        "script.jsonl",
        "events.jsonl",
        "witness.jsonl",
        "final.json",
    ] {
        if f.files.get(n) != clean.files.get(n) {
            return Err(r.bad(&format!("{n} is not the clean fixture's")));
        }
    }
    let [calibration] = &c.calibrations[..] else {
        return Err(r.bad("a fault case's clean fixture has one clock calibration"));
    };
    let (record, classified) = classify(
        &clean.script,
        &c.ledger,
        &s.faults,
        &calibration.capture_map,
        clean.id,
    )?;
    let bytes = canonical(&record)?;
    if sha256(bytes.as_bytes()) != script.classification_digest
        || f.files.get(CLASSIFICATION_FILE).map(Vec::as_slice) != Some(bytes.as_bytes())
    {
        return Err(Read {
            file: CLASSIFICATION_FILE,
        }
        .bad("the fault classification is not the reader's replay"));
    }
    manifest(f, clean, &classified, script.classification_digest)?;
    ledger(f, clean, &classified)?;
    plans(f, clean, &classified)?;
    Ok(classified)
}

fn without(v: &Value, keys: &[&str]) -> Value {
    let mut v = v.clone();
    if let Some(o) = v.as_object_mut() {
        for k in keys {
            o.remove(*k);
        }
    }
    v
}

fn manifest(
    f: &Fixture,
    clean: &Fixture,
    classified: &FaultClassification,
    digest: Digest,
) -> Result<()> {
    let r = Read {
        file: "manifest.json",
    };
    let (fm, cm) = (&f.manifest.raw, &clean.manifest.raw);
    let keys: BTreeSet<&String> = fm
        .as_object()
        .into_iter()
        .chain(cm.as_object())
        .flat_map(|o| o.keys())
        .collect();
    for k in keys {
        if !OWN.contains(&k.as_str()) && fm.get(k) != cm.get(k) {
            return Err(r.bad(&format!("{k} is not the clean fixture's")));
        }
    }
    let at = |v: &Value, k: &str| v.get(k).cloned().unwrap_or(Value::Null);
    if without(&at(fm, "capacities"), &["waveform_bytes"])
        != without(&at(cm, "capacities"), &["waveform_bytes"])
    {
        return Err(r.bad("capacities other than waveform bytes are the clean fixture's"));
    }
    // A case decodes its own plans' waveforms; every other check is the clean episode's.
    let checks = |m: &Value| {
        without(
            &at(m, "independent_checks"),
            &["fault_classification", "pcm"],
        )
    };
    if checks(fm) != checks(cm)
        || fm["independent_checks"]["fault_classification"]["input_hash"] != json!(to_hex(&digest))
    {
        return Err(r.bad(
            "independent checks are the clean fixture's, and the fault classification's input is its digest",
        ));
    }
    // The classification rests on the clean episode's waveforms, labels and
    // aggregate cross-check, and on this case's own decodes.
    let passed = |x: &Fixture, k: &str| {
        x.s1b
            .as_ref()
            .is_some_and(|s| s.checks.status[k] == GateStatus::Passed)
    };
    let rests = ["aggregate", "labels", "pcm"]
        .iter()
        .all(|k| passed(clean, k))
        && passed(f, "pcm");
    if passed(f, "fault_classification") != rests {
        return Err(r.bad(
            "the fault classification passes exactly when the clean episode's checks and this case's decodes do",
        ));
    }
    let kept = |x: &Fixture| -> Vec<_> {
        x.manifest
            .data
            .iter()
            .filter(|d| d.format != "f32" || d.name == x.manifest.capture)
            .cloned()
            .collect()
    };
    if kept(f) != kept(clean) {
        return Err(r.bad("the capture data are the clean fixture's"));
    }
    let counts = |m: &Value, regime: Option<&str>| {
        let mut o = without(&at(m, "opportunity_counts"), &["ledger_digest"]);
        for row in o["rows"].as_array_mut().into_iter().flatten() {
            if let Some(regime) = regime {
                row["regime"] = json!(regime);
            }
        }
        o
    };
    if counts(fm, None) != counts(cm, Some(classified.regime)) {
        return Err(r.bad("opportunity counts are the clean fixture's, in the fault's regime"));
    }

    let mut expected = BTreeMap::new();
    for e in r.array(r.get(fm, "expected_failures")?)? {
        let ids = r
            .array(r.get(e, "opportunity_ids")?)?
            .iter()
            .map(|o| r.opportunity(o))
            .collect::<Result<BTreeSet<_>>>()?;
        if r.string(r.get(e, "gate_id")?)? != "useful_decode"
            || r.string(r.get(e, "expected_status")?)? != "failed"
            || expected
                .insert(r.u32(r.get(e, "fault_id")?)?, ids)
                .is_some()
        {
            return Err(r.bad(
                "a fault case expects one useful-decode failure per fault that reaches a row",
            ));
        }
    }
    if expected != classified.reached {
        return Err(r.bad("expected failures are not the rows each fault reaches"));
    }
    Ok(())
}

/// Ledger fields a fault case may set itself.
const OPPORTUNITY_OWN: [&str; 3] = ["regime", "useful_decode_expected", "prerequisite_ids"];
/// What a continuation's default may change in its geometry: when it keys and how long.
const GEOMETRY_OWN: [&str; 4] = ["K_offset_ns", "U_offset_ns", "C_offset_ns", "sample_range"];

fn after(classified: &FaultClassification, o: OpportunityId) -> bool {
    classified
        .divergence
        .is_some_and(|d| o.raster_index > d.raster_index)
}

fn ledger(f: &Fixture, clean: &Fixture, classified: &FaultClassification) -> Result<()> {
    let r = Read {
        file: "ledger.jsonl",
    };
    let (fl, cl) = (
        lines(&f.files["ledger.jsonl"], r.file)?,
        lines(&clean.files["ledger.jsonl"], r.file)?,
    );
    if fl.len() != cl.len() {
        return Err(r.bad("a fault case keeps the clean ledger's lines"));
    }
    let geometry_of: BTreeMap<u32, OpportunityId> = clean
        .s1b
        .as_ref()
        .expect("a clean S1b fixture")
        .ledger
        .opportunities
        .iter()
        .filter_map(|o| Some((o.geometry_id?, o.opportunity_id)))
        .collect();
    let reached: BTreeSet<_> = classified.reached.values().flatten().copied().collect();
    for (a, b) in fl.iter().zip(&cl) {
        let (ta, pa) = r.tag(r.get(a, "record")?)?;
        let (tb, pb) = r.tag(r.get(b, "record")?)?;
        if a["seq"] != b["seq"] || ta != tb {
            return Err(r.bad("a fault case keeps the clean ledger's lines"));
        }
        let same = match ta {
            "geometry" => {
                let o = geometry_of.get(&r.u32(r.get(pb, "id")?)?).copied();
                if o.is_some_and(|o| after(classified, o)) {
                    without(pa, &GEOMETRY_OWN) == without(pb, &GEOMETRY_OWN)
                } else {
                    pa == pb
                }
            }
            "opportunity" => {
                let o = r.opportunity(r.get(pb, "opportunity_id")?)?;
                let owed = pb["classification"] == "protocol_owed";
                let from = classified
                    .divergence
                    .is_some_and(|d| owed && o.raster_index >= d.raster_index);
                let useful = if reached.contains(&o) {
                    json!("failed")
                } else if from {
                    json!("default")
                } else {
                    pb["useful_decode_expected"].clone()
                };
                let prerequisites = if after(classified, o) {
                    json!([])
                } else {
                    pb["prerequisite_ids"].clone()
                };
                without(pa, &OPPORTUNITY_OWN) == without(pb, &OPPORTUNITY_OWN)
                    && pa["regime"] == classified.regime
                    && pa["useful_decode_expected"] == useful
                    && pa["prerequisite_ids"] == prerequisites
            }
            _ => pa == pb,
        };
        if !same {
            return Err(r.bad(&format!(
                "ledger line {} is not the clean one as its fault case keeps it",
                a["seq"]
            )));
        }
    }
    Ok(())
}

/// Plan lines by raster slot and tag; `bound` lines under no slot.
fn by_slot(bytes: &[u8]) -> Result<BTreeMap<(Option<i64>, String), Vec<Value>>> {
    let r = Read {
        file: "plans.jsonl",
    };
    let mut out: BTreeMap<_, Vec<Value>> = BTreeMap::new();
    for v in lines(bytes, r.file)? {
        let (tag, p) = r.tag(&v)?;
        let slot = match tag {
            "bound" => None,
            _ => Some(r.opportunity(r.get(p, "opportunity_id")?)?.raster_index),
        };
        out.entry((slot, tag.to_owned()))
            .or_default()
            .push(p.clone());
    }
    Ok(out)
}

fn plans(f: &Fixture, clean: &Fixture, classified: &FaultClassification) -> Result<()> {
    let r = Read {
        file: "plans.jsonl",
    };
    let (fp, cp) = (
        by_slot(&f.files["plans.jsonl"])?,
        by_slot(&clean.files["plans.jsonl"])?,
    );
    let slots = |m: &BTreeMap<(Option<i64>, String), Vec<Value>>| -> BTreeSet<Option<i64>> {
        m.keys()
            .filter(|(_, t)| t == "capsule")
            .map(|(s, _)| *s)
            .collect()
    };
    if slots(&fp) != slots(&cp) {
        return Err(r.bad("a fault case plans the clean fixture's owed slots"));
    }
    let get = |m: &BTreeMap<(Option<i64>, String), Vec<Value>>, s: Option<i64>, t: &str| {
        m.get(&(s, t.to_owned())).cloned().unwrap_or_default()
    };
    if get(&fp, None, "bound") != get(&cp, None, "bound") {
        return Err(r.bad("bounds are the clean fixture's"));
    }
    let divergence = classified.divergence.map(|d| d.raster_index);
    let mut parity: [Option<(Value, Value)>; 2] = [None, None];
    for slot in slots(&cp) {
        let raster = slot.expect("a capsule names its slot");
        let (fc, cc) = (get(&fp, slot, "capsule"), get(&cp, slot, "capsule"));
        let capsule = &cc[0]["capsule"];
        let default = json!({"capsule": capsule["capsule_id"]});
        let edge = |e: &Value| {
            let mut e = e.clone();
            e["selected"] = default.clone();
            e
        };
        let same = match divergence {
            Some(d) if raster == d => {
                fc == cc
                    && get(&fp, slot, "row") == get(&cp, slot, "row")
                    && get(&fp, slot, "binding") == get(&cp, slot, "binding")
                    && get(&fp, slot, "edge")
                        == get(&cp, slot, "edge").iter().map(edge).collect::<Vec<_>>()
            }
            Some(d) if raster > d => {
                let binding = |b: &Value| {
                    let mut b = without(b, &["required_control_seq"]);
                    b["row_order"] = json!([]);
                    b
                };
                let mine = &fc[0]["capsule"];
                get(&fp, slot, "row").is_empty()
                    && without(&fc[0], &["capsule"]) == without(&cc[0], &["capsule"])
                    && mine["capsule_id"] == capsule["capsule_id"]
                    && mine["max_key_samples"] == mine["frames"]
                    && get(&fp, slot, "binding")
                        .iter()
                        .map(binding)
                        .collect::<Vec<_>>()
                        == get(&cp, slot, "binding")
                            .iter()
                            .map(binding)
                            .collect::<Vec<_>>()
                    && get(&fp, slot, "edge")
                        == get(&cp, slot, "edge").iter().map(edge).collect::<Vec<_>>()
            }
            _ => ["row", "capsule", "binding", "edge"]
                .iter()
                .all(|t| get(&fp, slot, t) == get(&cp, slot, t)),
        };
        if !same {
            return Err(r.bad(&format!(
                "slot {raster}: plans are the clean ones before the divergence and default-only after"
            )));
        }
        // From the divergence the default repeats one burst, in each slot's shift.
        if let Some(d) = divergence.filter(|&d| raster >= d) {
            let mine = &fc[0]["capsule"];
            let wave = (mine["waveform"].clone(), mine["frames"].clone());
            if *parity[((raster - d) & 1) as usize].get_or_insert_with(|| wave.clone()) != wave {
                return Err(r.bad(&format!(
                    "slot {raster}: the continuation repeats one burst in each shift"
                )));
            }
        }
    }
    if let [Some((_, even)), Some((_, odd))] = &parity
        && even != odd
    {
        return Err(r.bad("the continuation's two shifts are one burst's length"));
    }
    Ok(())
}
