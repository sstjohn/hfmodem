// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The independent checks an S1b fixture carries (S1b design §4.2): each status
//! held to the receipt or archive record it rests on. `perf/s1b_checks.py` makes
//! the decode and label receipts apart from the generator; the reader binds them
//! to the fixture's own files and holds every owed default to the burst before it.
use std::collections::BTreeMap;

use hfmodem_engine::boundary::*;
use serde_json::Value;

use super::{
    Manifest, Read, Result,
    s1b::{CHECKS, Classification, GateStatus, Ledger, S1bPlans, Selected},
};
use crate::digest::sha256;

pub const PCM_FILE: &str = "pcm_decode.json";
pub const LABELS_FILE: &str = "labels.json";
/// The reads per kind the archived exact cross-check made (S1 design §4.4).
const AGGREGATE_READS: u64 = 264;
const AGGREGATE_KINDS: [&str; 4] = ["packet", "control", "grid", "rolling"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Check {
    pub status: GateStatus,
    pub input_hash: Option<Digest>,
    pub receipt_hash: Option<Digest>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Checks {
    pub status: BTreeMap<&'static str, GateStatus>,
    /// What the receiver read in each waveform a plan names, once the decode
    /// check is not incomplete.
    pub decoded: BTreeMap<Digest, Value>,
}

/// An incomplete check read nothing, so it names no input or receipt.
fn unread(r: &Read, c: &Check, what: &str) -> Result<bool> {
    if c.status != GateStatus::Incomplete {
        return Ok(false);
    }
    if c.input_hash.is_some() || c.receipt_hash.is_some() {
        return Err(r.bad(&format!("the incomplete {what} check names evidence")));
    }
    Ok(true)
}

/// `receipt` when its check is not incomplete: a listed file, by digest.
fn receipt<'a>(
    r: &Read,
    files: &'a BTreeMap<String, Vec<u8>>,
    name: &str,
    c: &Check,
    input: &[u8],
) -> Result<Option<&'a [u8]>> {
    if unread(r, c, name)? {
        return Ok(None);
    }
    let bytes = files
        .get(name)
        .ok_or_else(|| r.bad(&format!("{name} is not a listed file")))?;
    if c.receipt_hash != Some(sha256(bytes)) || c.input_hash != Some(sha256(input)) {
        return Err(r.bad(&format!(
            "{name}: a check's receipt and input are its file and the one it read"
        )));
    }
    Ok(Some(bytes))
}

fn status(r: &Read, c: &Check, ok: bool, what: &str) -> Result<()> {
    if (c.status == GateStatus::Passed) != ok {
        return Err(r.bad(&format!("the {what} check's status is not its evidence")));
    }
    Ok(())
}

pub fn verify(
    m: &Manifest,
    files: &BTreeMap<String, Vec<u8>>,
    checks: &BTreeMap<&'static str, Check>,
    rows: &[PlanRow],
    capsules: &[(OpportunityId, u32, Capsule)],
    extra: &S1bPlans,
    ledger: &Ledger,
) -> Result<Checks> {
    let r = Read {
        file: "manifest.json",
    };
    let mut out = Checks {
        status: CHECKS.iter().map(|k| (*k, checks[k].status)).collect(),
        ..Checks::default()
    };

    // The archived exact check of 264 reads per kind over these tapes.
    let c = &checks["aggregate"];
    if !unread(&r, c, "aggregate")? {
        let d = r.get(r.get(&m.raw, "r5_join")?, "deterministic")?;
        let record = r.get(d, "archive_record")?;
        let counts = r.get(record, "counts")?;
        let mut ok = r.boolean(r.get(record, "passed")?)?;
        for k in AGGREGATE_KINDS {
            ok &= r.unsigned(r.get(counts, k)?)? == AGGREGATE_READS;
        }
        if c.input_hash != Some(r.digest(r.get(d, "sha256")?)?) {
            return Err(r.bad("the aggregate check reads the archived record r5_join names"));
        }
        status(&r, c, ok, "aggregate")?;
    }

    let c = &checks["labels"];
    if let Some(bytes) = receipt(&r, files, LABELS_FILE, c, &files["events.jsonl"])? {
        let l = Read { file: LABELS_FILE };
        let v = super::parse(bytes, LABELS_FILE)?;
        let mut ok = true;
        for row in l.array(l.get(&v, "rows")?)? {
            ok &= l.boolean(l.get(row, "ok")?)?;
        }
        status(&r, c, ok, "labels")?;
    }

    let c = &checks["pcm"];
    if let Some(bytes) = receipt(&r, files, PCM_FILE, c, &files["plans.jsonl"])? {
        let p = Read { file: PCM_FILE };
        let v = super::parse(bytes, PCM_FILE)?;
        let mut ok = true;
        for w in p.array(p.get(&v, "waveforms")?)? {
            let decoded = p.get(w, "decoded")?;
            // Two undecoded bursts agree on nothing.
            let read = matches!(
                decoded.get("kind").and_then(Value::as_str),
                Some("connect" | "packet" | "control")
            );
            ok &= read && p.get(w, "claim")? == decoded;
            if out
                .decoded
                .insert(p.digest(p.get(w, "digest")?)?, decoded.clone())
                .is_some()
            {
                return Err(p.bad("a waveform is decoded twice"));
            }
        }
        let named: std::collections::BTreeSet<Digest> = rows
            .iter()
            .map(|x| x.waveform.0)
            .chain(capsules.iter().map(|(_, _, c)| c.waveform.0))
            .collect();
        if out
            .decoded
            .keys()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            != named
        {
            return Err(p.bad("the decode covers exactly the waveforms the plans name"));
        }
        status(&r, c, ok, "pcm")?;
        if ok {
            repeats(&p, &out.decoded, rows, capsules, extra, ledger)?;
        }
    }
    Ok(out)
}

/// Each owed default, as the receiver reads it, is the burst selected at the
/// owed slot before it, in the shift the slots between them turn it to (S1
/// design §3.4).
fn repeats(
    p: &Read,
    decoded: &BTreeMap<Digest, Value>,
    rows: &[PlanRow],
    capsules: &[(OpportunityId, u32, Capsule)],
    extra: &S1bPlans,
    ledger: &Ledger,
) -> Result<()> {
    let capsule = |id: u64| {
        capsules
            .iter()
            .find(|(_, _, c)| c.capsule_id == id)
            .map(|x| x.2.waveform)
    };
    let selected = |o: OpportunityId| {
        extra
            .edges
            .iter()
            .find(|e| e.opportunity_id == o)
            .and_then(|e| match e.selected {
                Selected::Row(id) => rows.iter().find(|r| r.plan_id == id).map(|r| r.waveform),
                Selected::Capsule(id) => capsule(id),
            })
    };
    let shifted = |w: WaveformId, turn: bool| {
        let mut v = decoded[&w.0].clone();
        let invert = v.get("invert").and_then(Value::as_bool);
        if let (Some(i), Some(o)) = (invert, v.as_object_mut()) {
            o.insert("invert".into(), Value::Bool(i ^ turn));
        }
        v
    };
    let mut before: Option<(i64, WaveformId)> = None;
    for o in ledger
        .opportunities
        .iter()
        .filter(|o| o.classification == Classification::ProtocolOwed)
    {
        let raster = o.opportunity_id.raster_index;
        let default = o.default_capsule.and_then(capsule);
        if let (Some((at, last)), Some(default)) = (before, default)
            && shifted(last, (raster - at) & 1 == 1) != decoded[&default.0]
        {
            return Err(p.bad(&format!(
                "slot {raster}: the default is not the burst selected before it, in this slot's shift"
            )));
        }
        before = selected(o.opportunity_id).map(|w| (raster, w));
    }
    Ok(())
}
