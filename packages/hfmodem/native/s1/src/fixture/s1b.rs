// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The S1b fixture additions (S1b schemas §4.1–4.2): the version-2 manifest
//! fields, the plans' binding, edge and bound lines, the opportunity ledger and
//! the fault script, each validated against the others before activation.
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU32,
};

use hfmodem_engine::{boundary::*, p1::UnitPolicy};
use serde_json::Value;

use super::{FixtureError, Manifest, Op, Plans, Read, Result, ScriptLine, lines, plan_line};
use crate::digest::{sha256, to_hex};

pub const BLOCK_FRAMES: u32 = 128;
/// Notice beyond one output block (S1b schemas §4.1).
pub const NOTICE_SLACK_NS: u64 = 250_000;
/// One P1 raster slot.
pub const SLOT_SAMPLES: i64 = 60_000;
pub const CHECKS: [&str; 7] = [
    "occurrence",
    "aggregate",
    "labels",
    "pcm",
    "negatives",
    "perturbations",
    "fault_classification",
];
pub const CAPACITIES: [&str; 20] = [
    "requests",
    "outputs",
    "plan_rows",
    "key_plan_slots",
    "prepared_window_slots",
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
    "events",
    "waveform_bytes",
    "raw_history_samples",
    "tone_history_samples",
    "history_samples",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateStatus {
    Passed,
    Failed,
    Incomplete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selected {
    Row(u64),
    Capsule(u64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub opportunity_id: OpportunityId,
    pub path_id: u32,
    pub row_order: Vec<u64>,
    pub default_capsule: u64,
    pub required_control_seq: u64,
    pub provenance_id: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edge {
    pub opportunity_id: OpportunityId,
    pub path_id: u32,
    pub selected: Selected,
    pub transition_id: u32,
    pub next_path_id: u32,
    pub next_opportunity_id: Option<OpportunityId>,
    pub next_default: Option<u64>,
    pub obligation_end_id: Option<u64>,
    pub credit_delta: i32,
    pub provenance_id: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKind {
    Request,
    ReadySetBuild,
    ReadySetPublish,
}

/// A predeclared remaining-work bound from a separate bootstrap run (S1b design §3.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bound {
    pub id: u32,
    pub job_kind: JobKind,
    pub kind: Option<RxKind>,
    pub input_class: String,
    pub phase: String,
    pub max_remaining_units: u64,
    pub k: u32,
    pub k_step_cpu_max_ns: Option<u64>,
    pub dispatch_per_step_ns: Option<u64>,
    pub remaining_cpu_ns: Option<u64>,
    pub dispatch_ns: Option<u64>,
    pub interference_ns: Option<u64>,
    pub platform_id: String,
    pub host_id: String,
    pub build_id: Digest,
    pub policy_id: String,
    pub inventory_digest: Digest,
    pub bootstrap_receipt: Digest,
    pub target: bool,
    pub status: GateStatus,
}

/// The k-unit steps that poll `units` times at most (S1b schemas §4.2): every
/// step polls exactly k but the one that ends the read.
pub fn steps(units: u64, k: u32) -> u64 {
    units.div_ceil(u64::from(k))
}

/// The non-null bound fields that may carry an unknown reason.
pub const PROVISIONAL: [&str; 2] = ["dispatch_ns", "dispatch_per_step_ns"];

/// Units per ready-set step, for both jobs (S1b design §3.2, B7).
pub const READY_SET_K: NonZeroU32 = NonZeroU32::new(8).unwrap();
/// A build's units: one per row and one to seal.
pub const BUILD_UNITS_MAX: u64 = PLAN_ROWS_MAX as u64 + 1;
/// A publication's units: one to claim its slot, one per row and one to publish.
pub const PUBLISH_UNITS_MAX: u64 = PLAN_ROWS_MAX as u64 + 2;

/// Whether `b` gets a ready set: it has rows, and every row's read is
/// `present`. A binding with no rows has nothing to decide, and one whose
/// read is absent (past a smoke horizon) has nothing to decide it with.
pub fn builds_set(b: &Binding, rows: &[PlanRow], present: impl Fn(&RequestId) -> bool) -> bool {
    !b.row_order.is_empty()
        && b.row_order.iter().all(|id| {
            rows.iter()
                .find(|r| r.plan_id == *id)
                .is_some_and(|r| present(&r.required_request))
        })
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct S1bPlans {
    pub bindings: Vec<Binding>,
    pub edges: Vec<Edge>,
    pub bounds: Vec<Bound>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Classification {
    ProtocolOwed,
    IdOccupied,
    ReferenceIneligible,
    Ended,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionClass {
    Cs,
    Packet,
    Combined,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunEpoch {
    pub session_id: u128,
    pub config_gen: u64,
    pub authority_gen: u64,
    pub connect_gen: u32,
    pub grid_epoch: u32,
    pub capture_epochs: Epochs,
    pub output_epochs: Epochs,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opportunity {
    pub seq: u64,
    pub opportunity_id: OpportunityId,
    pub iss: bool,
    pub regime: String,
    pub epoch: RunEpoch,
    pub classification: Classification,
    pub classified_at_sample: i64,
    pub path_id: u32,
    pub geometry_id: Option<u32>,
    pub support_cutoff: Option<i64>,
    pub default_capsule: Option<u64>,
    pub required_requests: Vec<RequestId>,
    pub completion_class: CompletionClass,
    pub prerequisite_ids: Vec<u64>,
}

/// Output-referenced samples and ns offsets from the episode host origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub id: u32,
    pub capture_clock: ClockId,
    pub output_clock: ClockId,
    pub a_sample: i64,
    pub d_sample: i64,
    pub k_ns: i64,
    pub q_ns: i64,
    pub s_ns: i64,
    pub u_ns: i64,
    pub c_ns: i64,
    pub sample_range: SampleRange,
    pub key_lead_ns: u64,
    pub calibration_id: u32,
    pub uncertainty_ns: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObligationEnd {
    pub seq: u64,
    pub end_id: u64,
    pub effective_sample: i64,
    pub last_owed_id: Option<OpportunityId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    pub opportunities: Vec<Opportunity>,
    pub geometry: BTreeMap<u32, Geometry>,
    pub ends: Vec<ObligationEnd>,
    /// `(opportunity line seq superseded, revision line seq)`.
    pub revisions: Vec<(u64, u64)>,
    pub provenance: BTreeSet<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Calibration {
    pub id: u32,
    pub host_clock: ClockId,
    pub capture_map: SampleMap,
    pub output_map: SampleMap,
    pub output_notice_ns: u64,
    pub execution_margin_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Envelope {
    pub request: RequestId,
    pub terminal_frontier_bound: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lifetime {
    pub request: RequestId,
    pub last_selection: Option<OpportunityId>,
    pub release_deadline_sample: i64,
    pub capacity_submit_seq: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interleaving {
    pub script_seq: u64,
    pub request: RequestId,
    pub after_unit: u64,
    pub reset: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultAction {
    Gap(Gap),
    Delay { ns: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultRow {
    pub fault_id: u32,
    pub source_block_seq: u64,
    pub samples: SampleRange,
    pub action: FaultAction,
}

/// A fault case's script and the clean fixture it applies to (schemas §4.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultScript {
    pub name: String,
    pub clean_fixture_id: Digest,
    pub classification_digest: Digest,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S1b {
    pub calibrations: Vec<Calibration>,
    pub unit_policy: UnitPolicy,
    pub inventory_digest: Digest,
    pub publication_allowance_ns: u64,
    pub plans: S1bPlans,
    /// The bounds file's name and lines, schema-checked; whether they bind
    /// to this host and build is the runner's preflight (`crate::bounds`).
    pub bounds_file: Option<(String, Vec<Bound>)>,
    pub ledger: Ledger,
    pub envelopes: Vec<Envelope>,
    pub lifetimes: Vec<Lifetime>,
    pub interleavings: Vec<Interleaving>,
    pub fault_script: Option<FaultScript>,
    pub faults: Vec<FaultRow>,
    /// The reader's own replay of the fault script against its clean fixture,
    /// which `open` makes beside it.
    pub classification: Option<super::faults::FaultClassification>,
    pub history_samples: u64,
    pub owed: u64,
    pub checks: super::checks::Checks,
    /// What keeps a healthy episode from activating (S1b schemas §4.2): a
    /// missing bound or reserve file, an unchecked q, an independent check not
    /// passed. The reader parses such a fixture; the runner refuses it.
    pub incomplete: Vec<String>,
}

impl Read<'_> {
    /// The object with exactly these keys.
    fn exact<'a>(&self, v: &'a Value, keys: &[&str]) -> Result<&'a serde_json::Map<String, Value>> {
        let o = v.as_object().ok_or_else(|| self.bad("object"))?;
        if let Some(k) = keys.iter().find(|k| !o.contains_key(**k)) {
            return Err(self.bad(k));
        }
        if let Some(k) = o.keys().find(|k| !keys.contains(&k.as_str())) {
            return Err(self.bad(&format!("unknown field {k}")));
        }
        Ok(o)
    }

    fn opt<'a, T>(
        &self,
        v: &'a Value,
        f: impl FnOnce(&'a Value) -> Result<T>,
    ) -> Result<Option<T>> {
        if v.is_null() {
            Ok(None)
        } else {
            f(v).map(Some)
        }
    }

    fn list<'a, T>(&self, v: &'a Value, f: impl FnMut(&'a Value) -> Result<T>) -> Result<Vec<T>> {
        self.array(v)?.iter().map(f).collect()
    }

    fn text(&self, v: &Value) -> Result<String> {
        Some(self.string(v)?)
            .filter(|s| !s.is_empty())
            .map(Into::into)
            .ok_or_else(|| self.bad("empty string"))
    }

    fn status(&self, v: &Value) -> Result<GateStatus> {
        match self.string(v)? {
            "passed" => Ok(GateStatus::Passed),
            "failed" => Ok(GateStatus::Failed),
            "incomplete" => Ok(GateStatus::Incomplete),
            _ => Err(self.bad("status")),
        }
    }

    fn kind(&self, v: &Value) -> Result<RxKind> {
        let s = self.string(v)?;
        RxKind::ALL
            .into_iter()
            .find(|k| k.name() == s)
            .ok_or_else(|| self.bad("RxKind"))
    }

    fn epochs(&self, v: &Value) -> Result<Epochs> {
        self.exact(v, &["loss", "mapping"])?;
        Ok(Epochs {
            loss: self.u32(self.get(v, "loss")?)?,
            mapping: self.u32(self.get(v, "mapping")?)?,
        })
    }

    fn sample_map(&self, v: &Value) -> Result<SampleMap> {
        self.exact(
            v,
            &[
                "clock",
                "epochs",
                "origin_sample",
                "origin_ns",
                "rate",
                "rate_interval",
                "uncertainty_ns",
                "quality",
                "valid",
                "calibration_id",
            ],
        )?;
        let rate = self.rational(self.get(v, "rate")?)?;
        if rate.num() <= 0 {
            return Err(self.bad("rate"));
        }
        Ok(SampleMap {
            clock: ClockId(self.u32(self.get(v, "clock")?)?),
            epochs: self.epochs(self.get(v, "epochs")?)?,
            origin_sample: self.signed(self.get(v, "origin_sample")?)?,
            origin_ns: MonoNs(self.signed(self.get(v, "origin_ns")?)?),
            rate,
            rate_interval: self.range(self.get(v, "rate_interval")?)?,
            uncertainty_ns: self.u32(self.get(v, "uncertainty_ns")?)?,
            quality: match self.string(self.get(v, "quality")?)? {
                "qualified" => StampQuality::Qualified,
                "degraded" => StampQuality::Degraded,
                "unknown" => StampQuality::Unknown,
                _ => return Err(self.bad("quality")),
            },
            valid: self.range(self.get(v, "valid")?)?,
            calibration_id: self.u32(self.get(v, "calibration_id")?)?,
        })
    }

    fn run_epoch(&self, v: &Value) -> Result<RunEpoch> {
        let k = [
            "session_id",
            "config_gen",
            "authority_gen",
            "connect_gen",
            "grid_epoch",
            "capture_epochs",
            "output_epochs",
        ];
        self.exact(v, &k)?;
        Ok(RunEpoch {
            session_id: self.session(self.get(v, "session_id")?)?,
            config_gen: self.unsigned(self.get(v, "config_gen")?)?,
            authority_gen: self.unsigned(self.get(v, "authority_gen")?)?,
            connect_gen: self.u32(self.get(v, "connect_gen")?)?,
            grid_epoch: self.u32(self.get(v, "grid_epoch")?)?,
            capture_epochs: self.epochs(self.get(v, "capture_epochs")?)?,
            output_epochs: self.epochs(self.get(v, "output_epochs")?)?,
        })
    }

    fn classification(&self, v: &Value) -> Result<Classification> {
        Ok(match self.string(v)? {
            "protocol_owed" => Classification::ProtocolOwed,
            "id_occupied" => Classification::IdOccupied,
            "reference_ineligible" => Classification::ReferenceIneligible,
            "ended" => Classification::Ended,
            _ => return Err(self.bad("classification")),
        })
    }

    fn digests(&self, v: &Value) -> Result<Vec<Digest>> {
        self.list(v, |d| self.digest(d))
    }

    /// `{name, digest}` naming a listed fixture file, or null.
    fn named_file(&self, m: &Manifest, v: &Value) -> Result<Option<String>> {
        self.opt(v, |v| {
            let name = self.string(self.get(v, "name")?)?;
            let digest = self.digest(self.get(v, "digest")?)?;
            if !m.files.iter().any(|f| f.name == name && f.digest == digest) {
                return Err(self.bad(&format!("{name} is not a listed file with that digest")));
            }
            Ok(name.to_owned())
        })
    }
}

/// Plans version 2: the landed row and capsule lines, then binding, edge and
/// bound lines (S1b schemas §4.2).
pub fn decode_plans(bytes: &[u8]) -> Result<(Plans, S1bPlans)> {
    let r = Read {
        file: "plans.jsonl",
    };
    let (mut plans, mut extra) = ((Vec::new(), Vec::new()), S1bPlans::default());
    for v in lines(bytes, r.file)? {
        let (tag, f) = r.tag(&v)?;
        if plan_line(&r, tag, f, &mut plans)? {
            continue;
        }
        match tag {
            "binding" => {
                r.exact(
                    f,
                    &[
                        "opportunity_id",
                        "path_id",
                        "row_order",
                        "default_capsule",
                        "required_control_seq",
                        "provenance_id",
                    ],
                )?;
                extra.bindings.push(Binding {
                    opportunity_id: r.opportunity(r.get(f, "opportunity_id")?)?,
                    path_id: r.u32(r.get(f, "path_id")?)?,
                    row_order: r.list(r.get(f, "row_order")?, |v| r.unsigned(v))?,
                    default_capsule: r.unsigned(r.get(f, "default_capsule")?)?,
                    required_control_seq: r.unsigned(r.get(f, "required_control_seq")?)?,
                    provenance_id: r.u32(r.get(f, "provenance_id")?)?,
                })
            }
            "edge" => {
                r.exact(
                    f,
                    &[
                        "opportunity_id",
                        "path_id",
                        "selected",
                        "transition_id",
                        "next_path_id",
                        "next_opportunity_id",
                        "next_default",
                        "obligation_end_id",
                        "credit_delta",
                        "provenance_id",
                    ],
                )?;
                let selected = match r
                    .get(f, "selected")?
                    .as_object()
                    .filter(|o| o.len() == 1)
                    .and_then(|o| o.iter().next())
                {
                    Some((k, v)) if k == "row" => Selected::Row(r.unsigned(v)?),
                    Some((k, v)) if k == "capsule" => Selected::Capsule(r.unsigned(v)?),
                    _ => return Err(r.bad("selected is {row} or {capsule}")),
                };
                extra.edges.push(Edge {
                    opportunity_id: r.opportunity(r.get(f, "opportunity_id")?)?,
                    path_id: r.u32(r.get(f, "path_id")?)?,
                    selected,
                    transition_id: r.u32(r.get(f, "transition_id")?)?,
                    next_path_id: r.u32(r.get(f, "next_path_id")?)?,
                    next_opportunity_id: r
                        .opt(r.get(f, "next_opportunity_id")?, |v| r.opportunity(v))?,
                    next_default: r.opt(r.get(f, "next_default")?, |v| r.unsigned(v))?,
                    obligation_end_id: r.opt(r.get(f, "obligation_end_id")?, |v| r.unsigned(v))?,
                    credit_delta: r.i32(r.get(f, "credit_delta")?)?,
                    provenance_id: r.u32(r.get(f, "provenance_id")?)?,
                })
            }
            "bound" => extra.bounds.push(bound(&r, f)?),
            _ => return Err(r.bad("plan tag")),
        }
    }
    Ok((plans, extra))
}

/// A bootstrap's bounds file: bound lines alone, ids unique (S1b design §3.2).
pub fn decode_bounds(bytes: &[u8], file: &str) -> Result<Vec<Bound>> {
    let r = Read { file };
    let mut bounds: Vec<Bound> = Vec::new();
    for v in lines(bytes, r.file)? {
        let b = match r.tag(&v)? {
            ("bound", f) => bound(&r, f)?,
            _ => return Err(r.bad("a bounds file holds bound lines")),
        };
        if bounds.iter().any(|x| x.id == b.id) {
            return Err(r.bad("duplicate bound id"));
        }
        bounds.push(b);
    }
    Ok(bounds)
}

fn bound(r: &Read, f: &Value) -> Result<Bound> {
    r.exact(
        f,
        &[
            "id",
            "job_kind",
            "kind",
            "input_class",
            "phase",
            "max_remaining_units",
            "k",
            "k_step_cpu_max_ns",
            "dispatch_per_step_ns",
            "remaining_cpu_ns",
            "dispatch_ns",
            "interference_ns",
            "platform_id",
            "host_id",
            "build_id",
            "policy_id",
            "inventory_digest",
            "bootstrap_receipt",
            "evidence_class",
            "evidence_ids",
            "status",
            "unknown",
        ],
    )?;
    let job_kind = match r.string(r.get(f, "job_kind")?)? {
        "request" => JobKind::Request,
        "ready_set_build" => JobKind::ReadySetBuild,
        "ready_set_publish" => JobKind::ReadySetPublish,
        _ => return Err(r.bad("job_kind")),
    };
    let kind = r.opt(r.get(f, "kind")?, |v| r.kind(v))?;
    if (job_kind == JobKind::Request) != kind.is_some() {
        return Err(r.bad("a request bound names its kind; a ready-set bound none"));
    }
    let k = r.u32(r.get(f, "k")?)?;
    if k == 0 {
        return Err(r.bad("k"));
    }
    let units = r.unsigned(r.get(f, "max_remaining_units")?)?;
    let unknown = unknown_map(r, r.get(f, "unknown")?)?;
    let mut nulls = BTreeSet::new();
    let mut optional = |key: &'static str| -> Result<Option<u64>> {
        let v = r.opt(r.get(f, key)?, |v| r.unsigned(v))?;
        if v.is_none() {
            nulls.insert(key.to_owned());
        }
        Ok(v)
    };
    let per_step = optional("k_step_cpu_max_ns")?;
    let dispatch_per_step = optional("dispatch_per_step_ns")?;
    let remaining_cpu_ns = optional("remaining_cpu_ns")?;
    let dispatch_ns = optional("dispatch_ns")?;
    let interference_ns = optional("interference_ns")?;
    // A non-null dispatch term may carry a reason: S1's charge stands in for
    // S1b's until its own piece measures it (S1b design §8).
    if nulls.iter().any(|k| !unknown.contains_key(k))
        || unknown
            .keys()
            .any(|k| !nulls.contains(k) && !PROVISIONAL.contains(&k.as_str()))
    {
        return Err(r.bad(
            "every null bound field has an unknown reason, and only a dispatch term besides",
        ));
    }
    for (product, factor) in [
        (remaining_cpu_ns, per_step),
        (dispatch_ns, dispatch_per_step),
    ] {
        if let Some(p) = product
            && factor.and_then(|f| f.checked_mul(steps(units, k))) != Some(p)
        {
            return Err(r.bad(
                "a bound is its steps, ⌈max_remaining_units ÷ k⌉, times its per-step maximum",
            ));
        }
    }
    let target = match r.string(r.get(f, "evidence_class")?)? {
        "development" => false,
        "target" => true,
        _ => return Err(r.bad("evidence_class")),
    };
    r.digests(r.get(f, "evidence_ids")?)?;
    Ok(Bound {
        id: r.u32(r.get(f, "id")?)?,
        job_kind,
        kind,
        input_class: r.text(r.get(f, "input_class")?)?,
        phase: r.text(r.get(f, "phase")?)?,
        max_remaining_units: units,
        k,
        k_step_cpu_max_ns: per_step,
        dispatch_per_step_ns: dispatch_per_step,
        remaining_cpu_ns,
        dispatch_ns,
        interference_ns,
        platform_id: r.text(r.get(f, "platform_id")?)?,
        host_id: r.text(r.get(f, "host_id")?)?,
        build_id: r.digest(r.get(f, "build_id")?)?,
        policy_id: r.text(r.get(f, "policy_id")?)?,
        inventory_digest: r.digest(r.get(f, "inventory_digest")?)?,
        bootstrap_receipt: r.digest(r.get(f, "bootstrap_receipt")?)?,
        target,
        status: r.status(r.get(f, "status")?)?,
    })
}

fn unknown_map(r: &Read, v: &Value) -> Result<BTreeMap<String, String>> {
    let o = v.as_object().ok_or_else(|| r.bad("unknown"))?;
    o.iter().map(|(k, v)| Ok((k.clone(), r.text(v)?))).collect()
}

/// Every null leaf under `v`, array indices spelled `[*]`.
fn nulls(v: &Value, path: String, out: &mut BTreeSet<String>) {
    match v {
        Value::Null => {
            out.insert(path);
        }
        Value::Object(o) => {
            for (k, x) in o {
                let p = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                nulls(x, p, out);
            }
        }
        Value::Array(a) => {
            for x in a {
                nulls(x, format!("{path}[*]"), out);
            }
        }
        _ => {}
    }
}

/// Nulls the schema gives a meaning, so no unknown reason: no row reads the
/// request, or its outputs last to the final drain.
const DECLARED_NULLS: [&str; 2] = [
    "output_lifetimes[*].last_selection",
    "output_lifetimes[*].capacity_submit_seq",
];

/// The manifest fields version 2 adds; `fault_script` null means a clean fixture.
const FIELDS: [&str; 17] = [
    "pipeline",
    "pacing",
    "clock_calibrations",
    "unit_policy",
    "bounds_file",
    "allocation_inventory_file",
    "fault_script",
    "publication_allowance_ns",
    "reserves_file",
    "completion_envelopes",
    "output_lifetimes",
    "control_interleavings",
    "capacities",
    "opportunity_counts",
    "independent_checks",
    "expected_failures",
    "unknown",
];

fn decode_ledger(m: &Manifest, bytes: &[u8]) -> Result<Ledger> {
    let r = Read {
        file: "ledger.jsonl",
    };
    let mut ledger = Ledger::default();
    let mut seq = Sequence::default();
    let mut seen = BTreeMap::new();
    let provenance = |l: &Ledger, v: &Value| -> Result<u32> {
        let id = r.u32(v)?;
        if !l.provenance.contains(&id) {
            return Err(r.bad(&format!("provenance {id} is not defined before its use")));
        }
        Ok(id)
    };
    for v in lines(bytes, r.file)? {
        r.exact(&v, &["seq", "record"])?;
        let n = r.unsigned(r.get(&v, "seq")?)?;
        seq.accept(n).map_err(FixtureError::Seq)?;
        let (tag, f) = r.tag(r.get(&v, "record")?)?;
        match tag {
            "provenance" => {
                r.exact(
                    f,
                    &[
                        "id",
                        "source_path",
                        "source_revision",
                        "source_hash",
                        "line",
                        "reference_symbol",
                        "independent_evidence_ids",
                    ],
                )?;
                for k in ["source_path", "source_revision", "reference_symbol"] {
                    r.text(r.get(f, k)?)?;
                }
                r.digest(r.get(f, "source_hash")?)?;
                r.u32(r.get(f, "line")?)?;
                r.digests(r.get(f, "independent_evidence_ids")?)?;
                if !ledger.provenance.insert(r.u32(r.get(f, "id")?)?) {
                    return Err(r.bad("duplicate provenance id"));
                }
            }
            "geometry" => {
                let g = geometry(&r, f)?;
                if ledger.geometry.insert(g.id, g).is_some() {
                    return Err(r.bad("duplicate geometry id"));
                }
            }
            "opportunity" => {
                r.exact(
                    f,
                    &[
                        "opportunity_id",
                        "role",
                        "regime",
                        "epoch",
                        "classification",
                        "classified_at_sample",
                        "reference_reason",
                        "provenance_id",
                        "cause_evidence",
                        "path_id",
                        "geometry_id",
                        "support_cutoff",
                        "default_capsule",
                        "required_requests",
                        "completion_class",
                        "prerequisite_ids",
                        "expected_outcome",
                        "useful_decode_expected",
                    ],
                )?;
                let id = r.opportunity(r.get(f, "opportunity_id")?)?;
                let epoch = r.run_epoch(r.get(f, "epoch")?)?;
                if id.session_id != m.session_id
                    || epoch.session_id != m.session_id
                    || epoch.grid_epoch != id.grid_epoch
                    || (epoch.config_gen, epoch.authority_gen) != (m.config_gen, m.authority_gen)
                {
                    return Err(r.bad(&format!("opportunity {n} names another session or epoch")));
                }
                let classification = r.classification(r.get(f, "classification")?)?;
                if classification == Classification::IdOccupied {
                    return Err(
                        r.bad("an id_occupied slot needs an ID transaction S1b does not model")
                    );
                }
                if ledger.ends.last().is_some() != (classification == Classification::Ended) {
                    return Err(r.bad(&format!(
                        "opportunity {n}: ended exactly after an obligation end"
                    )));
                }
                let geometry_id = r.opt(r.get(f, "geometry_id")?, |v| r.u32(v))?;
                if let Some(g) = geometry_id
                    && !ledger.geometry.contains_key(&g)
                {
                    return Err(r.bad(&format!("geometry {g} is not defined before its use")));
                }
                let default_capsule = r.opt(r.get(f, "default_capsule")?, |v| r.unsigned(v))?;
                let owed = classification == Classification::ProtocolOwed;
                if owed && (geometry_id.is_none() || default_capsule.is_none()) {
                    return Err(r.bad(&format!("owed opportunity {n} lacks geometry or default")));
                }
                if !owed && default_capsule.is_some() {
                    return Err(r.bad(&format!("opportunity {n} is not owed but has a default")));
                }
                let expected = r.string(r.get(f, "expected_outcome")?)?;
                if (expected == "hit") != owed || !matches!(expected, "hit" | "not_owed") {
                    return Err(r.bad(&format!("opportunity {n}: owed rows expect a hit")));
                }
                r.text(r.get(f, "useful_decode_expected")?)?;
                r.text(r.get(f, "reference_reason")?)?;
                provenance(&ledger, r.get(f, "provenance_id")?)?;
                for c in r.array(r.get(f, "cause_evidence")?)? {
                    provenance(&ledger, c)?;
                }
                let iss = match r.string(r.get(f, "role")?)? {
                    "irs" => false,
                    "iss" => true,
                    _ => return Err(r.bad("role")),
                };
                let required_requests = r.list(r.get(f, "required_requests")?, |v| r.id(v))?;
                let completion_class = match r.string(r.get(f, "completion_class")?)? {
                    "cs" => CompletionClass::Cs,
                    "packet" => CompletionClass::Packet,
                    "combined" => CompletionClass::Combined,
                    "none" => CompletionClass::None,
                    _ => return Err(r.bad("completion_class")),
                };
                if (completion_class == CompletionClass::None) != required_requests.is_empty() {
                    return Err(r.bad(&format!(
                        "opportunity {n}: a completion class exactly when a request is required"
                    )));
                }
                if seen.insert(id, n).is_some() {
                    return Err(r.bad(&format!("opportunity {n} repeats an identity")));
                }
                ledger.opportunities.push(Opportunity {
                    seq: n,
                    opportunity_id: id,
                    iss,
                    regime: r.text(r.get(f, "regime")?)?,
                    epoch,
                    classification,
                    classified_at_sample: r.signed(r.get(f, "classified_at_sample")?)?,
                    path_id: r.u32(r.get(f, "path_id")?)?,
                    geometry_id,
                    support_cutoff: r.opt(r.get(f, "support_cutoff")?, |v| r.signed(v))?,
                    default_capsule,
                    required_requests,
                    completion_class,
                    prerequisite_ids: r.list(r.get(f, "prerequisite_ids")?, |v| r.unsigned(v))?,
                });
            }
            "revision" => {
                r.exact(
                    f,
                    &[
                        "opportunity_id",
                        "supersedes_seq",
                        "effective_sample",
                        "classification",
                        "reference_reason",
                        "provenance_id",
                        "cause_evidence",
                    ],
                )?;
                let id = r.opportunity(r.get(f, "opportunity_id")?)?;
                let s = r.unsigned(r.get(f, "supersedes_seq")?)?;
                if seen.get(&id) != Some(&s) {
                    return Err(r.bad("a revision supersedes an earlier line of its opportunity"));
                }
                if r.classification(r.get(f, "classification")?)? == Classification::IdOccupied {
                    return Err(
                        r.bad("an id_occupied slot needs an ID transaction S1b does not model")
                    );
                }
                r.signed(r.get(f, "effective_sample")?)?;
                r.text(r.get(f, "reference_reason")?)?;
                provenance(&ledger, r.get(f, "provenance_id")?)?;
                for c in r.array(r.get(f, "cause_evidence")?)? {
                    provenance(&ledger, c)?;
                }
                ledger.revisions.push((s, n));
            }
            "obligation_end" => {
                r.exact(
                    f,
                    &[
                        "end_id",
                        "cause",
                        "effective_sample",
                        "last_owed_id",
                        "authority_gen",
                        "intent_id",
                        "terminal_receipt_id",
                        "provenance_id",
                    ],
                )?;
                let end_id = r.unsigned(r.get(f, "end_id")?)?;
                if ledger.ends.iter().any(|e| e.end_id == end_id) {
                    return Err(r.bad("duplicate obligation end"));
                }
                let last_owed_id = r.opt(r.get(f, "last_owed_id")?, |v| r.opportunity(v))?;
                if let Some(o) = last_owed_id
                    && !ledger.opportunities.iter().any(|x| {
                        x.opportunity_id == o && x.classification == Classification::ProtocolOwed
                    })
                {
                    return Err(r.bad("last_owed_id names no earlier owed opportunity"));
                }
                if r.unsigned(r.get(f, "authority_gen")?)? != m.authority_gen {
                    return Err(r.bad("obligation end authority_gen"));
                }
                r.text(r.get(f, "cause")?)?;
                r.opt(r.get(f, "intent_id")?, |v| r.unsigned(v))?;
                r.opt(r.get(f, "terminal_receipt_id")?, |v| r.unsigned(v))?;
                provenance(&ledger, r.get(f, "provenance_id")?)?;
                ledger.ends.push(ObligationEnd {
                    seq: n,
                    end_id,
                    effective_sample: r.signed(r.get(f, "effective_sample")?)?,
                    last_owed_id,
                });
            }
            _ => return Err(r.bad("ledger tag")),
        }
    }
    // Every raster slot in the session interval has exactly one row.
    let mut previous: BTreeMap<u32, i64> = BTreeMap::new();
    for o in &ledger.opportunities {
        let id = o.opportunity_id;
        if let Some(p) = previous.insert(id.grid_epoch, id.raster_index)
            && id.raster_index != p + 1
        {
            return Err(r.bad(&format!(
                "raster slot {} follows {p}: a slot is missing",
                id.raster_index
            )));
        }
    }
    Ok(ledger)
}

fn geometry(r: &Read, f: &Value) -> Result<Geometry> {
    r.exact(
        f,
        &[
            "id",
            "capture_clock",
            "output_clock",
            "A_sample",
            "D_sample",
            "K_offset_ns",
            "Q_offset_ns",
            "S_offset_ns",
            "U_offset_ns",
            "C_offset_ns",
            "sample_range",
            "key_lead_ns",
            "calibration_id",
            "uncertainty_ns",
        ],
    )?;
    let ns = |k: &str| r.signed(r.get(f, k)?);
    Ok(Geometry {
        id: r.u32(r.get(f, "id")?)?,
        capture_clock: ClockId(r.u32(r.get(f, "capture_clock")?)?),
        output_clock: ClockId(r.u32(r.get(f, "output_clock")?)?),
        a_sample: ns("A_sample")?,
        d_sample: ns("D_sample")?,
        k_ns: ns("K_offset_ns")?,
        q_ns: ns("Q_offset_ns")?,
        s_ns: ns("S_offset_ns")?,
        u_ns: ns("U_offset_ns")?,
        c_ns: ns("C_offset_ns")?,
        sample_range: r.range(r.get(f, "sample_range")?)?,
        key_lead_ns: r.unsigned(r.get(f, "key_lead_ns")?)?,
        calibration_id: r.u32(r.get(f, "calibration_id")?)?,
        uncertainty_ns: r.u32(r.get(f, "uncertainty_ns")?)?,
    })
}

fn decode_faults(bytes: &[u8]) -> Result<Vec<FaultRow>> {
    let r = Read {
        file: "fault_script.jsonl",
    };
    let mut seq = Sequence::default();
    let mut out = Vec::new();
    for v in lines(bytes, r.file)? {
        r.exact(
            &v,
            &[
                "seq",
                "fault_id",
                "source_block_seq",
                "samples",
                "action",
                "gap",
                "delivery_delay_ns",
            ],
        )?;
        seq.accept(r.unsigned(r.get(&v, "seq")?)?)
            .map_err(FixtureError::Seq)?;
        let gap = r.get(&v, "gap")?;
        let delay = r.get(&v, "delivery_delay_ns")?;
        let action = match (
            r.string(r.get(&v, "action")?)?,
            gap.is_null(),
            delay.is_null(),
        ) {
            ("gap", false, true) => {
                let (tag, g) = r.tag(gap)?;
                FaultAction::Gap(match tag {
                    "known" => Gap::Known(r.unsigned(r.get(g, "samples")?)?),
                    "unknown" => Gap::Unknown {
                        uncertainty_samples: r.unsigned(r.get(g, "uncertainty_samples")?)?,
                    },
                    _ => return Err(r.bad("gap tag")),
                })
            }
            ("delay", true, false) => FaultAction::Delay {
                ns: r.unsigned(delay)?,
            },
            _ => return Err(r.bad("a fault row carries exactly its action's payload")),
        };
        out.push(FaultRow {
            fault_id: r.u32(r.get(&v, "fault_id")?)?,
            source_block_seq: r.unsigned(r.get(&v, "source_block_seq")?)?,
            samples: r.range(r.get(&v, "samples")?)?,
            action,
        });
    }
    Ok(out)
}

fn round_up_4096(n: i64) -> i64 {
    n.div_euclid(4096) * 4096 + if n.rem_euclid(4096) == 0 { 0 } else { 4096 }
}

/// Everything version 2 adds, checked against the script, events and data
/// before activation (S1b schemas §4.1–4.2).
pub fn check(
    m: &Manifest,
    script: &[ScriptLine],
    files: &BTreeMap<String, Vec<u8>>,
    plans: (Plans, S1bPlans),
) -> Result<(Plans, S1b)> {
    let r = Read {
        file: "manifest.json",
    };
    let v = &m.raw;
    for k in FIELDS {
        r.get(v, k)?;
    }
    if r.string(r.get(v, "pipeline")?)? != "s1b" {
        return Err(r.bad("pipeline"));
    }
    let pacing = r.exact(
        r.get(v, "pacing")?,
        &["rate", "accelerated", "block_frames"],
    )?;
    if r.rational(&pacing["rate"])? != Rational::integer(48_000)
        || r.boolean(&pacing["accelerated"])?
        || r.u32(&pacing["block_frames"])? != BLOCK_FRAMES
    {
        return Err(r.bad("pacing is 48 kHz, unaccelerated, 128-frame blocks"));
    }
    let unknown = unknown_map(&r, r.get(v, "unknown")?)?;
    let mut null_paths = BTreeSet::new();
    for k in FIELDS {
        if k != "fault_script" && k != "unknown" {
            nulls(&v[k], k.to_owned(), &mut null_paths);
        }
    }
    null_paths.retain(|p| !DECLARED_NULLS.contains(&p.as_str()));
    if null_paths != unknown.keys().cloned().collect() {
        let missing: Vec<_> = null_paths
            .iter()
            .filter(|p| !unknown.contains_key(*p))
            .collect();
        let stale: Vec<_> = unknown
            .keys()
            .filter(|p| !null_paths.contains(*p))
            .collect();
        return Err(r.bad(&format!(
            "every null has an unknown reason and every reason a null: missing {missing:?}, stale {stale:?}"
        )));
    }

    let profile_rate = r.rational(r.get(r.get(v, "clock_profile")?, "rate")?)?;
    let mut calibrations = Vec::new();
    for c in r.array(r.get(v, "clock_calibrations")?)? {
        r.exact(
            c,
            &[
                "id",
                "calibration_id",
                "host_clock",
                "capture_map",
                "output_map",
                "output_notice_ns",
                "execution_margin_ns",
                "uncertainty_basis",
                "source_id",
            ],
        )?;
        let id = r.u32(r.get(c, "id")?)?;
        let calibration_id = r.u32(r.get(c, "calibration_id")?)?;
        let capture_map = r.sample_map(r.get(c, "capture_map")?)?;
        let output_map = r.sample_map(r.get(c, "output_map")?)?;
        let host_clock = ClockId(r.u32(r.get(c, "host_clock")?)?);
        // The singular clock_profile stays authoritative (Fixture:851).
        if capture_map.rate != profile_rate || output_map.rate != profile_rate {
            return Err(r.bad("a calibration disagrees with clock_profile's rate"));
        }
        if capture_map.calibration_id != calibration_id
            || output_map.calibration_id != calibration_id
            || capture_map.clock != host_clock
            || output_map.clock != host_clock
        {
            return Err(r.bad("a calibration's maps name another calibration or clock"));
        }
        let notice = r.unsigned(r.get(c, "output_notice_ns")?)?;
        let block = (u128::from(BLOCK_FRAMES) * 1_000_000_000 * u128::from(output_map.rate.den()))
            .div_ceil(output_map.rate.num() as u128);
        if u128::from(notice) < block + u128::from(NOTICE_SLACK_NS) {
            return Err(r.bad("output notice is under one block plus 250 us"));
        }
        r.text(r.get(c, "uncertainty_basis")?)?;
        r.u32(r.get(c, "source_id")?)?;
        if calibrations
            .iter()
            .any(|x: &Calibration| x.id == calibration_id)
            || id != calibration_id
        {
            return Err(r.bad("calibration ids"));
        }
        calibrations.push(Calibration {
            id: calibration_id,
            host_clock,
            capture_map,
            output_map,
            output_notice_ns: notice,
            execution_margin_ns: r.unsigned(r.get(c, "execution_margin_ns")?)?,
        });
    }
    if calibrations.is_empty() {
        return Err(r.bad("no clock calibration"));
    }

    let u = r.exact(
        r.get(v, "unit_policy")?,
        &[
            "id",
            "units_per_step",
            "inventory_digest",
            "dispatch_calibration_id",
            "timing_evidence",
        ],
    )?;
    let unit_policy = UnitPolicy::named(r.string(&u["id"])?).ok_or_else(|| r.bad("unit policy"))?;
    let per_kind = u["units_per_step"]
        .as_object()
        .ok_or_else(|| r.bad("units_per_step"))?;
    if per_kind.len() != RxKind::ALL.len()
        || RxKind::ALL.into_iter().any(|k| {
            per_kind.get(k.name()).and_then(Value::as_u64) != Some(unit_policy.k(k).get().into())
        })
    {
        return Err(r.bad("units_per_step differs from the named policy"));
    }
    let inventory_digest = r.digest(&u["inventory_digest"])?;
    r.opt(&u["dispatch_calibration_id"], |v| r.u32(v))?;
    r.boolean(&u["timing_evidence"])?;

    let bounds_file = r
        .named_file(m, r.get(v, "bounds_file")?)?
        .map(|name| {
            let bounds = decode_bounds(&files[&name], &name)?;
            Ok::<_, FixtureError>((name, bounds))
        })
        .transpose()?;
    let reserves_file = r.named_file(m, r.get(v, "reserves_file")?)?;
    let a = r.exact(
        r.get(v, "allocation_inventory_file")?,
        &["name", "digest", "status"],
    )?;
    match (
        r.string(&a["status"])?,
        a["name"].is_null(),
        a["digest"].is_null(),
    ) {
        ("pending", true, true) => {}
        ("inventoried" | "converted", false, false) => {
            let name = r.string(&a["name"])?;
            let digest = r.digest(&a["digest"])?;
            if !m.files.iter().any(|f| f.name == name && f.digest == digest) {
                return Err(r.bad("allocation inventory is not a listed file"));
            }
        }
        _ => return Err(r.bad("allocation inventory: pending has no file, inventoried one")),
    }
    let publication_allowance_ns = r.unsigned(r.get(v, "publication_allowance_ns")?)?;

    let ((rows, capsules), extra) = plans;
    let ledger = decode_ledger(m, &files["ledger.jsonl"])?;
    let negative = m.kind == super::Kind::Negative;

    let (fault_script, faults) = match r.get(v, "fault_script")? {
        Value::Null => (None, Vec::new()),
        f => {
            r.exact(
                f,
                &[
                    "name",
                    "digest",
                    "clean_fixture_id",
                    "classification_digest",
                ],
            )?;
            let name = r.named_file(m, f)?.ok_or_else(|| r.bad("fault_script"))?;
            let faults = decode_faults(&files[&name])?;
            let script = FaultScript {
                name,
                clean_fixture_id: r.digest(&f["clean_fixture_id"])?,
                classification_digest: r.digest(&f["classification_digest"])?,
            };
            (Some(script), faults)
        }
    };

    // Script requests, their commits, and the events' decision digests.
    let mut requests = BTreeMap::new();
    for l in script {
        if let Op::Request(q) = &l.op
            && requests.insert(q.id, (l.seq, q)).is_some()
        {
            return Err(r.bad("a script request id repeats"));
        }
    }
    let ev = Read {
        file: "events.jsonl",
    };
    let mut decisions = BTreeMap::new();
    for e in lines(&files["events.jsonl"], ev.file)? {
        if let Some(x) = e.get("event").and_then(|x| x.get("verdict")) {
            decisions.insert(
                ev.id(ev.get(x, "id")?)?,
                ev.digest(ev.get(x, "decision_digest")?)?,
            );
        }
    }

    // Plans closure (S1b schemas §4.2).
    let p = Read {
        file: "plans.jsonl",
    };
    type Key = (OpportunityId, u32);
    let mut caps: BTreeMap<Key, Capsule> = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for (o, path, c) in &capsules {
        if c.capsule_id == 0 || !ids.insert(c.capsule_id) {
            return Err(p.bad("capsule ids are positive and unique; 0 is the terminal sentinel"));
        }
        if c.frames > c.max_key_samples {
            return Err(p.bad("a capsule outruns its legal key range"));
        }
        if caps.insert((*o, *path), *c).is_some() {
            return Err(p.bad("two capsules for one opportunity and path"));
        }
    }
    let mut by_plan = BTreeMap::new();
    for row in &rows {
        if by_plan.insert(row.plan_id, row).is_some() {
            return Err(p.bad("duplicate plan id"));
        }
        let key = (row.opportunity_id, row.path_id);
        let c = caps
            .get(&key)
            .ok_or_else(|| p.bad(&format!("row {} has no default capsule", row.plan_id)))?;
        if row.frames > c.max_key_samples {
            return Err(p.bad(&format!("row {} outruns its legal key range", row.plan_id)));
        }
        if decisions.get(&row.required_request) != Some(&row.required_decision) {
            return Err(p.bad(&format!(
                "row {} requires a decision its request's verdict does not carry",
                row.plan_id
            )));
        }
    }
    let mut bindings = BTreeMap::new();
    for b in &extra.bindings {
        let key = (b.opportunity_id, b.path_id);
        let mut order = b.row_order.clone();
        order.sort_unstable();
        let mut mine: Vec<_> = rows
            .iter()
            .filter(|x| (x.opportunity_id, x.path_id) == key)
            .map(|x| x.plan_id)
            .collect();
        mine.sort_unstable();
        if b.row_order.len() > PLAN_ROWS_MAX || order != mine {
            return Err(p.bad("a binding orders exactly its opportunity's rows, at most 32"));
        }
        if caps.get(&key).map(|c| c.capsule_id) != Some(b.default_capsule) {
            return Err(p.bad("a binding's default is its opportunity's capsule"));
        }
        if !ledger.provenance.contains(&b.provenance_id) {
            return Err(p.bad("binding provenance"));
        }
        if !script.iter().any(|l| {
            l.seq == b.required_control_seq
                && matches!(
                    l.op,
                    Op::Commit(_) | Op::Cancel(_) | Op::ClearMemory | Op::Reset { .. }
                )
        }) {
            return Err(p.bad("required_control_seq names no script control"));
        }
        if bindings.insert(key, b).is_some() {
            return Err(p.bad("two bindings for one opportunity and path"));
        }
    }
    if caps.keys().any(|k| !bindings.contains_key(k)) {
        return Err(p.bad("a capsule without a binding"));
    }
    let mut selected_rows = BTreeSet::new();
    for e in &extra.edges {
        let key = (e.opportunity_id, e.path_id);
        let b = bindings
            .get(&key)
            .ok_or_else(|| p.bad("an edge for an unbound opportunity"))?;
        match e.selected {
            Selected::Row(id) if b.row_order.contains(&id) => {
                let row = by_plan[&id];
                if row.transition_id != e.transition_id
                    || row.next_default != e.next_default.unwrap_or(0)
                    || row.credit_delta != e.credit_delta
                {
                    return Err(p.bad(&format!("row {id} disagrees with its edge")));
                }
                selected_rows.insert(id);
            }
            Selected::Capsule(id) if id == b.default_capsule => {}
            _ => return Err(p.bad("an edge selects what its opportunity does not offer")),
        }
        match (e.next_opportunity_id, e.next_default, e.obligation_end_id) {
            (Some(n), Some(d), None) => {
                if caps.get(&(n, e.next_path_id)).map(|c| c.capsule_id) != Some(d) {
                    return Err(p.bad("an edge's next default is not its next opportunity's"));
                }
            }
            (None, None, Some(end)) => {
                if !ledger.ends.iter().any(|x| x.end_id == end) {
                    return Err(p.bad("an edge ends at no obligation end"));
                }
            }
            _ => return Err(p.bad("an edge either continues or ends its obligations")),
        }
        if !ledger.provenance.contains(&e.provenance_id) {
            return Err(p.bad("edge provenance"));
        }
    }
    // A fault case offers its divergence's row and takes the default; the
    // comparison with its clean fixture holds it to exactly that.
    if selected_rows.len() != rows.len() && (fault_script.is_none() || negative) {
        return Err(p.bad("a row no recorded edge selects"));
    }
    for k in bindings.keys() {
        if !extra
            .edges
            .iter()
            .any(|e| (e.opportunity_id, e.path_id) == *k)
        {
            return Err(p.bad("an opportunity without a recorded edge"));
        }
    }
    let mut bound_ids = BTreeSet::new();
    for b in &extra.bounds {
        if !bound_ids.insert(b.id) {
            return Err(p.bad("duplicate bound id"));
        }
    }

    // PCM: every waveform a plan names is listed f32 data of its length.
    let pcm: BTreeMap<_, _> = m
        .data
        .iter()
        .filter(|d| d.format == "f32")
        .map(|d| (d.digest, d.frames))
        .collect();
    for (w, frames) in rows
        .iter()
        .map(|x| (x.waveform, x.frames))
        .chain(capsules.iter().map(|(_, _, c)| (c.waveform, c.frames)))
    {
        if pcm.get(&w.0) != Some(&u64::from(frames)) {
            return Err(p.bad(&format!(
                "waveform {} is not listed PCM of its length",
                to_hex(&w.0)
            )));
        }
    }

    // The ledger against plans, script and calibrations.
    let l = Read {
        file: "ledger.jsonl",
    };
    let mut owed = 0u64;
    let mut last_d: BTreeMap<u32, (i64, i64)> = BTreeMap::new();
    let mut counts: BTreeMap<(bool, String), [u64; 4]> = BTreeMap::new();
    for o in &ledger.opportunities {
        let class = o.classification as usize;
        counts.entry((o.iss, o.regime.clone())).or_default()[class] += 1;
        for q in &o.required_requests {
            if !requests.contains_key(q) {
                return Err(l.bad(&format!(
                    "opportunity {} requires an unknown request",
                    o.seq
                )));
            }
        }
        if let [q] = o.required_requests[..]
            && o.support_cutoff != Some(requests[&q].1.cutoff_sample)
        {
            return Err(l.bad(&format!(
                "opportunity {}'s support cutoff is not its request's",
                o.seq
            )));
        }
        let key = (o.opportunity_id, o.path_id);
        if o.classification != Classification::ProtocolOwed {
            if bindings.contains_key(&key) {
                return Err(l.bad(&format!("opportunity {} is not owed but has plans", o.seq)));
            }
            continue;
        }
        owed += 1;
        let c = caps
            .get(&key)
            .ok_or_else(|| l.bad(&format!("owed opportunity {} has no capsule", o.seq)))?;
        if o.default_capsule != Some(c.capsule_id) {
            return Err(l.bad(&format!(
                "opportunity {}'s default is not its capsule",
                o.seq
            )));
        }
        let mine: BTreeSet<_> = rows
            .iter()
            .filter(|x| (x.opportunity_id, x.path_id) == key)
            .map(|x| x.plan_id)
            .collect();
        if o.prerequisite_ids.iter().any(|id| !mine.contains(id)) {
            return Err(l.bad(&format!("opportunity {} names another's plan", o.seq)));
        }
        let g = ledger.geometry[&o.geometry_id.unwrap()];
        let cal = calibrations
            .iter()
            .find(|x| x.id == g.calibration_id)
            .ok_or_else(|| l.bad("geometry names no calibration"))?;
        let at = |s: i64| {
            cal.output_map
                .edge_to_ns(s)
                .map(|n| n.0)
                .map_err(|_| l.bad(&format!("geometry {} lies outside its output map", g.id)))
        };
        let d = at(g.d_sample)?;
        let q = d.checked_sub(cal.output_notice_ns as i64);
        if g.capture_clock != cal.capture_map.clock
            || g.output_clock != cal.output_map.clock
            || Some(g.q_ns) != q
            || Some(g.s_ns) != g.q_ns.checked_sub(cal.execution_margin_ns as i64)
        {
            return Err(l.bad(&format!(
                "geometry {}: Q = map(D) - notice, S = Q - margin",
                g.id
            )));
        }
        if g.sample_range.begin() != g.d_sample
            || g.sample_range.end() - g.d_sample != i64::from(c.max_key_samples)
            || g.c_ns != at(g.sample_range.end())?
            || g.u_ns != at(g.d_sample + i64::from(c.frames))?
            || g.k_ns > d
            || g.u_ns > g.c_ns
        {
            return Err(l.bad(&format!(
                "geometry {}: K <= map(D) < U <= C over the capsule's legal range",
                g.id
            )));
        }
        // The P1 grid advances by exactly one slot of samples per raster index.
        let id = o.opportunity_id;
        if let Some((index, sample)) = last_d.insert(id.grid_epoch, (id.raster_index, g.d_sample))
            && g.d_sample - sample != (id.raster_index - index) * SLOT_SAMPLES
        {
            return Err(l.bad(&format!("geometry {} is off the 60,000-sample grid", g.id)));
        }
    }
    for (k, _) in bindings.iter() {
        if !ledger.opportunities.iter().any(|o| {
            (o.opportunity_id, o.path_id) == *k && o.classification == Classification::ProtocolOwed
        }) && !negative
        {
            return Err(l.bad("plans for an opportunity the ledger does not owe"));
        }
    }

    // History from completion frontiers (S1b design §4.1).
    let envelopes = r.list(r.get(v, "completion_envelopes")?, |e| {
        r.exact(
            e,
            &["request", "terminal_frontier_bound", "basis", "evidence_id"],
        )?;
        r.text(&e["basis"])?;
        r.opt(&e["evidence_id"], |v| r.digest(v))?;
        Ok(Envelope {
            request: r.id(&e["request"])?,
            terminal_frontier_bound: r.signed(&e["terminal_frontier_bound"])?,
        })
    })?;
    // Ingest stops at EOF, so a read released after it completes at EOF.
    let eof = script
        .iter()
        .find_map(|l| match l.op {
            Op::Eof { final_sample } => Some(final_sample),
            _ => None,
        })
        .unwrap_or(m.horizon_sample);
    let mut covered = BTreeSet::new();
    let (mut raw, mut tone) = (0i64, 0i64);
    for e in &envelopes {
        let (_, q) = requests
            .get(&e.request)
            .ok_or_else(|| r.bad("an envelope for no script request"))?;
        if !covered.insert(e.request)
            || e.terminal_frontier_bound < q.release_sample.min(eof)
            || e.terminal_frontier_bound > eof.min(m.horizon_sample)
        {
            return Err(r.bad("one envelope per request, from its release to EOF"));
        }
        let held = e.terminal_frontier_bound - 4096 * q.support.begin().div_euclid(4096);
        raw = raw.max(held);
        if q.params.kind() != RxKind::Profile {
            tone = tone.max(held);
        }
    }
    if covered.len() != requests.len() {
        return Err(r.bad("a script request without a completion envelope"));
    }
    let capacities = r.exact(r.get(v, "capacities")?, &CAPACITIES)?;
    let history = round_up_4096(raw).max(round_up_4096(tone));
    let cap = |k: &str| capacities[k].as_i64();
    if cap("raw_history_samples") != Some(raw)
        || cap("tone_history_samples") != Some(tone)
        || cap("history_samples") != Some(history)
        || m.limits.history_samples as i64 != history
        || m.limits.tone_history_samples as i64 != history
    {
        return Err(
            r.bad("history is the larger rounded completion-frontier requirement, both rings")
        );
    }
    for k in CAPACITIES {
        r.opt(&capacities[k], |v| r.unsigned(v))?;
    }
    if cap("requests") != Some(requests.len() as i64)
        || cap("plan_rows") != Some(PLAN_ROWS_MAX as i64)
        || cap("outputs").is_none_or(|n| n <= 0)
    {
        return Err(r.bad("capacities"));
    }

    let selections: BTreeMap<RequestId, Vec<OpportunityId>> =
        rows.iter().fold(BTreeMap::new(), |mut acc, x| {
            acc.entry(x.required_request)
                .or_default()
                .push(x.opportunity_id);
            acc
        });
    let lifetimes = r.list(r.get(v, "output_lifetimes")?, |e| {
        r.exact(
            e,
            &[
                "request",
                "last_selection",
                "release_deadline_sample",
                "capacity_submit_seq",
            ],
        )?;
        Ok(Lifetime {
            request: r.id(&e["request"])?,
            last_selection: r.opt(&e["last_selection"], |v| r.opportunity(v))?,
            release_deadline_sample: r.signed(&e["release_deadline_sample"])?,
            capacity_submit_seq: r.opt(&e["capacity_submit_seq"], |v| r.unsigned(v))?,
        })
    })?;
    let mut covered = BTreeSet::new();
    for x in &lifetimes {
        let (seq, _) = requests
            .get(&x.request)
            .ok_or_else(|| r.bad("a lifetime for no script request"))?;
        if !covered.insert(x.request) {
            return Err(r.bad("one output lifetime per request"));
        }
        if x.last_selection
            != selections
                .get(&x.request)
                .and_then(|s| s.iter().max().copied())
        {
            return Err(r.bad("last_selection is the last row that reads the request"));
        }
        if x.release_deadline_sample > m.horizon_sample
            || x.capacity_submit_seq.is_some_and(|s| {
                s <= *seq
                    || !requests
                        .values()
                        .any(|(rs, q)| *rs == s && q.release_sample == x.release_deadline_sample)
            })
        {
            return Err(r.bad("a release deadline is a later submit or the final drain"));
        }
    }
    if covered.len() != requests.len() {
        return Err(r.bad("a script request without an output lifetime"));
    }

    let interleavings = r.list(r.get(v, "control_interleavings")?, |e| {
        r.exact(e, &["script_seq", "request", "after_unit", "action"])?;
        let request = r.id(&e["request"])?;
        let script_seq = r.unsigned(&e["script_seq"])?;
        if !requests.contains_key(&request) || !script.iter().any(|l| l.seq == script_seq) {
            return Err(r.bad("an interleaving names no script line or request"));
        }
        Ok(Interleaving {
            script_seq,
            request,
            after_unit: r.unsigned(&e["after_unit"])?,
            reset: match r.string(&e["action"])? {
                "cancel" => false,
                "reset" => true,
                _ => return Err(r.bad("interleaving action")),
            },
        })
    })?;
    if !negative && !interleavings.is_empty() {
        return Err(r.bad("control interleavings belong to negative fixtures"));
    }

    let oc = r.exact(
        r.get(v, "opportunity_counts")?,
        &["rows", "q", "generator_q", "ledger_digest", "evidence_ids"],
    )?;
    let mut claimed = BTreeMap::new();
    for row in r.array(&oc["rows"])? {
        r.exact(
            row,
            &[
                "role",
                "regime",
                "protocol_owed",
                "id_occupied",
                "reference_ineligible",
                "ended",
            ],
        )?;
        let iss = match r.string(&row["role"])? {
            "irs" => false,
            "iss" => true,
            _ => return Err(r.bad("role")),
        };
        let mut n = [0u64; 4];
        for (i, k) in [
            "protocol_owed",
            "id_occupied",
            "reference_ineligible",
            "ended",
        ]
        .into_iter()
        .enumerate()
        {
            n[i] = r.unsigned(&row[k])?;
        }
        if claimed.insert((iss, r.text(&row["regime"])?), n).is_some() {
            return Err(r.bad("opportunity count rows repeat"));
        }
    }
    let q = r.opt(&oc["q"], |v| r.unsigned(v))?;
    if claimed != counts
        || r.unsigned(&oc["generator_q"])? != owed
        || q.is_some_and(|q| q != owed)
        || r.digest(&oc["ledger_digest"])? != sha256(&files["ledger.jsonl"])
    {
        return Err(r.bad("opportunity counts disagree with the ledger"));
    }
    r.digests(&oc["evidence_ids"])?;
    if owed == 0 && !negative {
        return Err(r.bad("q = 0: an episode owes no opportunity"));
    }

    let raw_checks = r.exact(r.get(v, "independent_checks")?, &CHECKS)?;
    let mut incomplete = Vec::new();
    let mut checks = BTreeMap::new();
    for k in CHECKS {
        let c = r.exact(&raw_checks[k], &["status", "input_hash", "receipt_hash"])?;
        let status = r.status(&c["status"])?;
        if status != GateStatus::Passed {
            incomplete.push(format!("independent check {k}"));
        }
        checks.insert(
            k,
            super::checks::Check {
                status,
                input_hash: r.opt(&c["input_hash"], |v| r.digest(v))?,
                receipt_hash: r.opt(&c["receipt_hash"], |v| r.digest(v))?,
            },
        );
    }
    let checks = super::checks::verify(m, files, &checks, &rows, &capsules, &extra, &ledger)?;
    for e in r.array(r.get(v, "expected_failures")?)? {
        r.exact(
            e,
            &[
                "fault_id",
                "gate_id",
                "expected_status",
                "opportunity_ids",
                "allowed_divergence",
            ],
        )?;
        let fault = r.u32(&e["fault_id"])?;
        if !faults.iter().any(|f| f.fault_id == fault) {
            return Err(r.bad("an expected failure names no scripted fault"));
        }
        r.text(&e["gate_id"])?;
        r.status(&e["expected_status"])?;
        r.text(&e["allowed_divergence"])?;
        for o in r.array(&e["opportunity_ids"])? {
            let o = r.opportunity(o)?;
            if !ledger.opportunities.iter().any(|x| x.opportunity_id == o) {
                return Err(r.bad("an expected failure names no ledger opportunity"));
            }
        }
    }
    if bounds_file.is_none() {
        incomplete.push("bounds_file".into());
    }
    if reserves_file.is_none() {
        incomplete.push("reserves_file".into());
    }
    if q.is_none() {
        incomplete.push("opportunity_counts.q".into());
    }

    Ok((
        (rows, capsules),
        S1b {
            calibrations,
            unit_policy,
            inventory_digest,
            publication_allowance_ns,
            plans: extra,
            bounds_file,
            ledger,
            envelopes,
            lifetimes,
            interleavings,
            fault_script,
            faults,
            classification: None,
            history_samples: history as u64,
            owed,
            checks,
            incomplete,
        },
    ))
}
