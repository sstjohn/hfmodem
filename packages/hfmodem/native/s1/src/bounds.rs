// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Development remaining-work bounds (S1b design §3.2, B4a). A separate
//! bootstrap run on the host measures them and writes a receipt beside
//! them; each bound follows from that receipt by one rule, and an episode's
//! preflight admits only bounds from its own build, policy, input class and
//! host, measured by another run.
use std::{sync::OnceLock, time::SystemTime};

use hfmodem_engine::{
    boundary::{Digest, RxKind},
    p1::{Arithmetic, Config, Tones, UnitPolicy},
    receive::spectral::FftCache,
};
use serde_json::{Value, json};

use crate::{
    digest::{from_hex, sha256, to_hex},
    fixture::{
        self, Fixture,
        s1b::{self, Bound, GateStatus, JobKind},
    },
    harness::{self, Loaded},
    meter, provenance,
    units::Units,
};

pub type Result<T> = std::result::Result<T, String>;

pub const RECEIPT_SCHEMA: &str = "hfmodem-s1b-bootstrap-v2";
/// The schema `hfmodem-s1a bounds` wrote, before the bootstrap moved to the
/// paced runner, which also measures the ready-set jobs.
pub const RECEIPT_SCHEMA_S1A: &str = "hfmodem-s1b-bootstrap-v1";
pub const FROM_S1A: &str = "bounds made by hfmodem-s1a; re-run hfmodem-s1b bounds";
pub const BOUNDS_FILE: &str = "bounds.jsonl";
pub const RECEIPT_FILE: &str = "bootstrap.json";
/// Every bound is a job's remaining work at its start. A read that has
/// polled d times has at most ⌈(max_remaining_units - d) ÷ k⌉ steps left,
/// so a resume needs no bound of its own.
pub const PHASE: &str = "start";

const INTERFERENCE: &str = "kept separate: the paced run's own interference upper bound (§5.1)";
/// Why both dispatch terms of every row are provisional (S1b design §8).
pub const DISPATCH: &str =
    "S1's empty-call charge, provisional until the S1b dispatch-charge piece";
const NO_SETS: &str = "the episode builds no ready set";
const NO_TRIALS: &str = "no ready-set trials ran";
const READY_JOBS: [JobKind; 2] = [JobKind::ReadySetBuild, JobKind::ReadySetPublish];
const READY_BASIS: [&str; 2] = [
    "structural: one unit per row of a full set and one to seal",
    "structural: one unit to claim its slot, one per row of a full set and one to publish",
];

pub fn job_name(j: JobKind) -> &'static str {
    match j {
        JobKind::Request => "request",
        JobKind::ReadySetBuild => "ready_set_build",
        JobKind::ReadySetPublish => "ready_set_publish",
    }
}

/// A ready-set job's units at most, by the structure of a full set.
pub fn structural(j: JobKind) -> u64 {
    match j {
        JobKind::ReadySetBuild => s1b::BUILD_UNITS_MAX,
        _ => s1b::PUBLISH_UNITS_MAX,
    }
}

/// A receipt of this schema, or why not. One `hfmodem-s1a bounds` wrote
/// names the command that replaced it.
fn schema(v: &Value) -> Result<()> {
    match v["schema"].as_str() {
        Some(RECEIPT_SCHEMA) => Ok(()),
        Some(RECEIPT_SCHEMA_S1A) => Err(FROM_S1A.into()),
        _ => Err("not a bootstrap receipt".into()),
    }
}

/// The read settings besides k that change how many polls a read makes or
/// what a step costs. Trial recording runs every packet pass to its end;
/// request tones build their bank inside each read; the history decides
/// which supports are complete; the comparator registry names the output
/// paths the digest encodes, a checkpoint every 4096 bytes. `rebuild` is
/// not one, since the bootstrap measures both modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reads {
    pub trials: bool,
    pub tones: Tones,
    pub arithmetic: Arithmetic,
    pub history_samples: u32,
    pub hann_cache_blocks: u32,
    /// The comparator registry file's SHA-256.
    pub comparators: Digest,
}

const TONES: [(Tones, &str); 2] = [(Tones::Request, "request"), (Tones::Stream, "stream")];
const ARITHMETIC: [(Arithmetic, &str); 2] =
    [(Arithmetic::Scalar, "scalar"), (Arithmetic::Neon, "neon")];

fn name<T: PartialEq>(table: &[(T, &'static str)], t: T) -> &'static str {
    table.iter().find(|(x, _)| *x == t).unwrap().1
}

impl Reads {
    pub fn of(c: &Config, comparators: Digest) -> Self {
        Self {
            trials: c.trials,
            tones: c.tones,
            arithmetic: c.arithmetic,
            history_samples: c.history_samples,
            hann_cache_blocks: c.hann_cache_blocks,
            comparators,
        }
    }

    fn json(&self) -> Value {
        json!({"trials": self.trials, "tones": name(&TONES, self.tones),
            "arithmetic": name(&ARITHMETIC, self.arithmetic),
            "history_samples": self.history_samples, "hann_cache_blocks": self.hann_cache_blocks,
            "comparators": to_hex(&self.comparators)})
    }

    fn from_json(v: &Value) -> Result<Self> {
        let bad = |k: &str| format!("receipt provenance.reads.{k}");
        fn named<T: Copy>(table: &[(T, &str)], v: &Value) -> Option<T> {
            table.iter().find(|(_, n)| v == *n).map(|(t, _)| *t)
        }
        let count = |k: &str| {
            v[k].as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| bad(k))
        };
        Ok(Self {
            trials: v["trials"].as_bool().ok_or_else(|| bad("trials"))?,
            tones: named(&TONES, &v["tones"]).ok_or_else(|| bad("tones"))?,
            arithmetic: named(&ARITHMETIC, &v["arithmetic"]).ok_or_else(|| bad("arithmetic"))?,
            history_samples: count("history_samples")?,
            hann_cache_blocks: count("hann_cache_blocks")?,
            comparators: v["comparators"]
                .as_str()
                .and_then(from_hex)
                .ok_or_else(|| bad("comparators"))?,
        })
    }
}

/// What a bound is bound to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    /// `None` for a build whose source had no identity: it binds nothing.
    pub build_id: Option<Digest>,
    pub policy_id: String,
    pub reads: Reads,
    pub input_class: String,
    pub platform_id: String,
    /// `None` for a host without a machine identity: it binds nothing.
    pub host_id: Option<String>,
}

impl Provenance {
    /// This build on this host, reading under `reads` and digesting by the
    /// registry `comparators`. Without a unit policy a step is a whole read,
    /// which no bound covers.
    pub fn here(reads: &Config, comparators: Digest, input_class: String) -> Self {
        Self {
            build_id: provenance::build_id(),
            policy_id: reads.unit_policy.map_or("none", |p| p.id).into(),
            reads: Reads::of(reads, comparators),
            input_class,
            platform_id: provenance::platform_id(),
            host_id: provenance::host_id(),
        }
    }

    fn json(&self) -> Value {
        json!({"build_id": self.build_id.as_ref().map(to_hex), "policy_id": self.policy_id,
            "reads": self.reads.json(), "input_class": self.input_class,
            "platform_id": self.platform_id, "host_id": self.host_id})
    }

    fn fields(&self) -> [(&'static str, String); 11] {
        let r = &self.reads;
        [
            (
                "build_id",
                self.build_id.as_ref().map_or("unknown".into(), to_hex),
            ),
            ("policy_id", self.policy_id.clone()),
            ("trials", r.trials.to_string()),
            ("tones", name(&TONES, r.tones).into()),
            ("arithmetic", name(&ARITHMETIC, r.arithmetic).into()),
            ("history_samples", r.history_samples.to_string()),
            ("hann_cache_blocks", r.hann_cache_blocks.to_string()),
            ("comparators", to_hex(&r.comparators)),
            ("input_class", self.input_class.clone()),
            ("platform_id", self.platform_id.clone()),
            ("host_id", self.host_id.clone().unwrap_or("unknown".into())),
        ]
    }

    fn from_json(v: &Value) -> Result<Self> {
        let text = |k: &str| {
            v[k].as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .ok_or(format!("receipt provenance.{k}"))
        };
        Ok(Self {
            build_id: match &v["build_id"] {
                Value::Null => None,
                id => Some(
                    id.as_str()
                        .and_then(from_hex)
                        .ok_or("receipt provenance.build_id")?,
                ),
            },
            policy_id: text("policy_id")?,
            reads: Reads::from_json(&v["reads"])?,
            input_class: text("input_class")?,
            platform_id: text("platform_id")?,
            host_id: match &v["host_id"] {
                Value::Null => None,
                _ => Some(text("host_id")?),
            },
        })
    }
}

/// This process's run: bounds whose receipt names it were measured by the
/// run that would use them.
pub fn run_id() -> &'static str {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        let wall = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seed = format!(
            "{}:{}:{wall}:{}",
            std::process::id(),
            meter::monotonic_ns(),
            meter::host()
        );
        to_hex(&sha256(seed.as_bytes()))
    })
}

/// The tape and everything that changes how far a job runs: the role,
/// then a digest of the capture's data, every script line but capture
/// blocks and U operations, in order, the fault script and the plans'
/// binding lines, in order. Requests,
/// commits, clears, cancels and resets are all there, because packet
/// memory decides how many passes a packet read makes; a fault case's
/// gap changes what it reads.
pub fn input_class(f: &Fixture) -> Result<String> {
    let m = &f.manifest;
    let role = m
        .data
        .iter()
        .find(|d| d.format == "i16")
        .map(|d| d.name.trim_end_matches(".wav"))
        .ok_or("the fixture names no tape")?;
    let capture = m
        .data
        .iter()
        .find(|d| d.name == m.capture)
        .ok_or("capture names no data entry")?;
    let script = f
        .files
        .get("script.jsonl")
        .ok_or("the fixture has no script")?;
    let mut history = Vec::new();
    for line in script.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
        let v: Value = serde_json::from_slice(line).map_err(|e| format!("script: {e}"))?;
        let op = v["op"].as_object().ok_or("script line without an op")?;
        if !op.contains_key("block") && !op.contains_key("u_op") {
            history.push(v["op"].clone());
        }
    }
    let fault = match f.s1b.as_ref().and_then(|s| s.fault_script.as_ref()) {
        None => Value::Null,
        Some(s) => {
            let bytes = f
                .files
                .get(&s.name)
                .ok_or("the fault script is not listed")?;
            json!({"name": s.name, "digest": to_hex(&sha256(bytes))})
        }
    };
    // A binding decides which sets run, how many rows each has and how many
    // ring slots a claim scans.
    let mut bindings = Vec::new();
    let plans = f.files.get("plans.jsonl").map_or(&[][..], Vec::as_slice);
    for line in plans.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
        let v: Value = serde_json::from_slice(line).map_err(|e| format!("plans: {e}"))?;
        if let Some(b) = v.get("binding") {
            bindings.push(b.clone());
        }
    }
    let reads = json!({"capture": to_hex(&capture.digest), "history": history,
        "fault_script": fault, "bindings": bindings});
    let reads = fixture::canonical(&reads).map_err(|e| format!("script: {e:?}"))?;
    Ok(format!("{role}:{}", to_hex(&sha256(reads.as_bytes()))))
}

fn kind_named(name: &str) -> Result<RxKind> {
    RxKind::ALL
        .into_iter()
        .find(|k| k.name() == name)
        .ok_or(format!("unknown kind {name}"))
}

/// One kind's reads and steps over every bootstrap pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Measured {
    pub reads: u64,
    /// The most driver polls any one read made, preparation and terminal
    /// poll included.
    pub polls_max: u64,
    pub steps: u64,
    pub step_cpu_max_ns: u64,
    pub step_polls_max: u64,
}

/// One ready-set job kind over every trial (S1b design §8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadyMeasured {
    pub jobs: u64,
    /// The most units one job made.
    pub units_max: u64,
    pub steps: u64,
    pub step_cpu_max_ns: u64,
    pub step_polls_max: u64,
    /// Jobs whose every step ran after a cache sweep.
    pub cold: u64,
}

/// A bootstrap run's measurements, before they become its receipt.
pub struct Bootstrap {
    pub provenance: Provenance,
    pub run_id: String,
    pub fixture: Digest,
    pub policy: UnitPolicy,
    pub repeat: u32,
    /// S1's dispatch charge, p99.9 and maximum.
    pub dispatch_ns: (u64, u64),
    /// By `RxKind as usize`; a kind no read had stays default.
    pub kinds: [Measured; RxKind::ALL.len()],
    /// The sets one episode builds, and so the trials a pass runs of each job.
    pub sets: u64,
    /// Build, then publication: `None` until the paced runner's trials fill it.
    pub ready: Option<[ReadyMeasured; 2]>,
    pub build: Value,
    pub platform: Value,
}

impl Bootstrap {
    /// Shared and rebuilt passes at `policy`, each cold, `repeat` times,
    /// calling `after_pass` after each. Every maximum is the largest seen: a
    /// bound has no use for a recurring value.
    pub fn measure(
        l: &Loaded,
        policy: UnitPolicy,
        repeat: u32,
        caps: Value,
        after_pass: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Self> {
        // The receipt names these settings; the passes read as production does, trials off.
        let reads = harness::config(&l.fixture, 0, 0, false, Some(policy));
        if repeat == 0 {
            return Err("--repeat must be at least 1".into());
        }
        if l.fixture
            .s1b
            .as_ref()
            .is_some_and(|s| s.fault_script.is_some())
        {
            return Err(
                "this harness applies no fault script, so a fault case has no \
                        bootstrap before the paced runner (B7)"
                    .into(),
            );
        }
        // The paced runner aborts a read in flight only where a control
        // interleaving says so, and this harness steps every read to its
        // verdict first. Such a script's later reads are not the ones measured
        // here: after an abort they can run colder, since FFT plans are
        // evicted in transform order.
        if l.fixture
            .s1b
            .as_ref()
            .is_some_and(|s| !s.interleavings.is_empty())
        {
            return Err(
                "a script that cancels or resets mid-read has no bootstrap: \
                        this harness never aborts a read in flight"
                    .into(),
            );
        }
        let dispatch_ns = harness::dispatch_charge(false)?;
        let mut kinds = [Measured::default(); RxKind::ALL.len()];
        for _ in 0..repeat {
            for rebuild in [false, true] {
                let mut units = Units::default();
                FftCache.forget();
                let s = harness::inventory(l, rebuild, false, Some(policy), &mut units)?;
                for v in &s.verdicts {
                    let m = &mut kinds[kind_named(v.kind)? as usize];
                    m.reads += 1;
                    m.polls_max = m.polls_max.max(v.verdict.counters.polls);
                }
                for (name, step) in &units.steps {
                    let m = &mut kinds[kind_named(name)? as usize];
                    m.steps += step.n;
                    m.step_cpu_max_ns = m.step_cpu_max_ns.max(step.cpu_ns);
                    m.step_polls_max = m.step_polls_max.max(step.polls);
                }
                after_pass()?;
            }
        }
        let mut platform = provenance::platform(caps, meter::threads(), meter::threads());
        // A receipt a fixture lists is canonical JSON, which carries no float.
        let p = platform.as_object_mut().unwrap();
        p.remove("load");
        p.insert(
            "load_milli".into(),
            json!(meter::load().map(|l| l.map(|x| (x * 1000.0).round() as u64))),
        );
        // For a reader; `host_id` is what binds.
        p.insert("nodename".into(), json!(meter::host()));
        Ok(Self {
            provenance: Provenance::here(&reads, l.registry_digest, input_class(&l.fixture)?),
            run_id: run_id().into(),
            fixture: l.fixture.id,
            policy,
            repeat,
            dispatch_ns,
            kinds,
            sets: sets(&l.fixture) as u64,
            ready: None,
            build: provenance::build(),
            platform,
        })
    }

    /// The receipt, canonical: the bounds file's rows follow from it alone.
    pub fn receipt(&self) -> Vec<u8> {
        let p = &self.provenance;
        let measured = || {
            RxKind::ALL
                .into_iter()
                .filter(|&k| self.kinds[k as usize].reads > 0)
        };
        let mut inventory: Vec<Value> = measured()
            .map(|k| {
                json!({"job_kind": "request", "kind": k.name(), "input_class": p.input_class,
                    "phase": PHASE, "max_remaining_units": self.kinds[k as usize].polls_max,
                    "basis": "the most driver polls one read of this kind made in any pass; \
                              every step polls exactly k but the one that ends the read",
                    "evidence_ids": [to_hex(&self.fixture)]})
            })
            .collect();
        let ready = self.ready.filter(|_| self.sets > 0);
        let mut unmeasured = json!({"interference_ns": INTERFERENCE, "dispatch_ns": DISPATCH});
        if ready.is_none() {
            let why = if self.sets == 0 { NO_SETS } else { NO_TRIALS };
            for j in READY_JOBS {
                unmeasured[job_name(j)] = json!(why);
            }
        }
        for (i, m) in ready.iter().flatten().enumerate() {
            inventory.push(json!({"job_kind": job_name(READY_JOBS[i]), "kind": null,
                "input_class": p.input_class, "phase": PHASE, "max_remaining_units": m.units_max,
                "basis": READY_BASIS[i], "evidence_ids": [to_hex(&self.fixture)]}));
        }
        let mut steps: serde_json::Map<_, _> = measured()
            .map(|k| {
                let m = &self.kinds[k as usize];
                (
                    k.name().to_string(),
                    json!({"k": self.policy.k(k).get(), "n": m.steps,
                        "cpu_max_ns": m.step_cpu_max_ns, "polls_max": m.step_polls_max,
                        "reads": m.reads}),
                )
            })
            .collect();
        for (i, m) in ready.iter().flatten().enumerate() {
            steps.insert(
                job_name(READY_JOBS[i]).into(),
                json!({"k": s1b::READY_SET_K.get(), "n": m.steps, "cpu_max_ns": m.step_cpu_max_ns,
                    "polls_max": m.step_polls_max, "jobs": m.jobs, "cold": m.cold}),
            );
        }
        let receipt = json!({
            "schema": RECEIPT_SCHEMA,
            "evidence_class": "development",
            "acceptance": "development bounds for this host; not target bounds",
            "run_id": self.run_id,
            "provenance": p.json(),
            "build": self.build,
            "platform": self.platform,
            "fixture": to_hex(&self.fixture),
            "unit_policy": {"id": self.policy.id, "units_per_step": RxKind::ALL.iter()
                .map(|&k| (k.name().to_string(), json!(self.policy.k(k).get())))
                .collect::<serde_json::Map<_, _>>()},
            "passes": {"modes": ["shared", "rebuilt"], "repeat": self.repeat, "fft_plans": "cold"},
            "dispatch": {"p99_9_ns": self.dispatch_ns.0, "max_ns": self.dispatch_ns.1},
            "remaining_inventory": inventory,
            "steps": steps,
            "ready_sets": {"sets_per_pass": self.sets},
            "unmeasured": unmeasured,
        });
        fixture::canonical(&receipt)
            .expect("a receipt is integral")
            .into_bytes()
    }
}

fn number(v: &Value, what: &str) -> Result<u64> {
    v.as_u64().ok_or(format!("receipt {what}"))
}

/// The bound rows a receipt implies: for each kind, the steps its largest
/// remaining polls take at k, times its largest step, plus that many
/// dispatches, with checked arithmetic. Every step but a job's last polls
/// exactly k, and the largest step is over every step, the last included.
/// A ready-set job's units are structural, at `READY_SET_K`, and a receipt
/// measures both jobs or neither.
pub fn derive(receipt: &[u8]) -> Result<Vec<Value>> {
    let v: Value = serde_json::from_slice(receipt).map_err(|e| format!("receipt: {e}"))?;
    schema(&v)?;
    if v["evidence_class"] != "development" {
        return Err("a bootstrap receipt is development evidence".into());
    }
    let p = Provenance::from_json(&v["provenance"])?;
    let build_id = p
        .build_id
        .ok_or("the bootstrap's build had no source identity; its bounds bind to nothing")?;
    let host_id = p
        .host_id
        .as_ref()
        .ok_or("the bootstrap's host had no machine identity; its bounds bind to nothing")?;
    let policy = UnitPolicy::named(&p.policy_id).ok_or("receipt names an unknown policy")?;
    let per_kind = &v["unit_policy"]["units_per_step"];
    if v["unit_policy"]["id"] != p.policy_id.as_str()
        || RxKind::ALL
            .into_iter()
            .any(|k| per_kind[k.name()].as_u64() != Some(policy.k(k).get().into()))
    {
        return Err("receipt units_per_step differ from its named policy".into());
    }
    let dispatch = number(&v["dispatch"]["max_ns"], "dispatch.max_ns")?;
    let inventory = &v["remaining_inventory"];
    let inventory_digest = sha256(
        fixture::canonical(inventory)
            .map_err(|e| format!("receipt remaining_inventory: {e:?}"))?
            .as_bytes(),
    );
    let fixture = v["fixture"].as_str().ok_or("receipt fixture")?;
    let mut rows = Vec::new();
    for (id, r) in inventory
        .as_array()
        .ok_or("receipt remaining_inventory")?
        .iter()
        .enumerate()
    {
        let job = match r["job_kind"].as_str() {
            Some("request") => JobKind::Request,
            Some("ready_set_build") => JobKind::ReadySetBuild,
            Some("ready_set_publish") => JobKind::ReadySetPublish,
            _ => return Err("receipt remaining_inventory: job_kind".into()),
        };
        let (name, kind, k) = match job {
            JobKind::Request => {
                let kind = kind_named(r["kind"].as_str().unwrap_or_default())?;
                (kind.name(), json!(kind.name()), policy.k(kind).get())
            }
            ready => {
                if !r["kind"].is_null() {
                    return Err(format!("{}: a ready-set job has no kind", job_name(ready)));
                }
                (job_name(ready), Value::Null, s1b::READY_SET_K.get())
            }
        };
        if r["phase"] != PHASE {
            return Err(format!("{name}: a bootstrap measures starts"));
        }
        if r["input_class"] != p.input_class.as_str() {
            return Err(format!("{name}: inventory of another input class"));
        }
        if rows
            .iter()
            .any(|b: &Value| b["job_kind"] == job_name(job) && b["kind"] == kind)
        {
            return Err(format!("{name}: inventoried twice"));
        }
        let units = number(&r["max_remaining_units"], "max_remaining_units")?;
        if job != JobKind::Request && units != structural(job) {
            return Err(format!(
                "{name}: {units} units, not the structural {}",
                structural(job)
            ));
        }
        let step = &v["steps"][name];
        if number(&step["k"], "steps.k")? != u64::from(k) {
            return Err(format!("{name}: steps measured another k"));
        }
        if number(&step["polls_max"], "steps.polls_max")? > u64::from(k) {
            return Err(format!("{name}: a step polled past k = {k}"));
        }
        let per_step = number(&step["cpu_max_ns"], "steps.cpu_max_ns")?;
        let steps = s1b::steps(units, k);
        let overflow = || format!("{name}: the bound overflows");
        rows.push(json!({
            "id": id, "job_kind": job_name(job), "kind": kind, "input_class": p.input_class,
            "phase": PHASE, "max_remaining_units": units, "k": k,
            "k_step_cpu_max_ns": per_step, "dispatch_per_step_ns": dispatch,
            "remaining_cpu_ns": steps.checked_mul(per_step).ok_or_else(overflow)?,
            "dispatch_ns": steps.checked_mul(dispatch).ok_or_else(overflow)?,
            "interference_ns": null,
            "platform_id": p.platform_id, "host_id": host_id,
            "build_id": to_hex(&build_id), "policy_id": p.policy_id,
            "inventory_digest": to_hex(&inventory_digest),
            "bootstrap_receipt": to_hex(&sha256(receipt)),
            "evidence_class": "development", "evidence_ids": [fixture],
            "status": "passed", "unknown": {"interference_ns": INTERFERENCE,
                "dispatch_ns": DISPATCH, "dispatch_per_step_ns": DISPATCH},
        }));
    }
    let ready = READY_JOBS.map(|j| rows.iter().any(|b| b["job_kind"] == job_name(j)));
    if ready[0] != ready[1] {
        return Err("a receipt measures both ready-set jobs or neither".into());
    }
    Ok(rows)
}

/// The bounds file: one canonical `bound` line per row.
pub fn encode(rows: &[Value]) -> Vec<u8> {
    let mut out = Vec::new();
    for r in rows {
        out.extend(
            fixture::canonical(&json!({"bound": r}))
                .expect("a bound is integral")
                .bytes(),
        );
        out.push(b'\n');
    }
    out
}

/// The bounds, if their receipt was measured by another run with `expect`'s
/// provenance and every line follows from it.
pub fn read(bounds: &[u8], receipt: &[u8], expect: &Provenance) -> Result<Vec<Bound>> {
    let v: Value = serde_json::from_slice(receipt).map_err(|e| format!("receipt: {e}"))?;
    schema(&v)?;
    match v["run_id"].as_str() {
        None | Some("") => return Err("the receipt names no run".into()),
        Some(r) if r == run_id() => {
            return Err(
                "this run measured these bounds; a run's own durations cannot bound it".into(),
            );
        }
        Some(_) => {}
    }
    let measured = Provenance::from_json(&v["provenance"])?;
    if measured.build_id.is_none() || expect.build_id.is_none() {
        return Err("an unknown build identity binds no bounds".into());
    }
    if measured.host_id.is_none() || expect.host_id.is_none() {
        return Err("an unknown host identity binds no bounds".into());
    }
    for ((field, got), (_, want)) in measured.fields().into_iter().zip(expect.fields()) {
        if got != want {
            return Err(format!(
                "the bounds are for {field} {got}; this run's is {want}"
            ));
        }
    }
    let derived = encode(&derive(receipt)?);
    if bounds != derived {
        let lines = |b: &[u8]| b.split_inclusive(|c| *c == b'\n').count();
        let line = bounds
            .split_inclusive(|c| *c == b'\n')
            .zip(derived.split_inclusive(|c| *c == b'\n'))
            .position(|(a, b)| a != b)
            .unwrap_or(lines(bounds).min(lines(&derived)));
        return Err(format!(
            "bound line {line} does not follow from its receipt"
        ));
    }
    fixture::s1b::decode_bounds(bounds, BOUNDS_FILE).map_err(|e| format!("{e:?}"))
}

/// A bound an episode cannot start without.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Need {
    pub job_kind: JobKind,
    pub kind: Option<RxKind>,
}

impl std::fmt::Display for Need {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let job = job_name(self.job_kind);
        match self.kind {
            Some(k) => write!(f, "bound {job}/{}/{PHASE}", k.name()),
            None => write!(f, "bound {job}/{PHASE}"),
        }
    }
}

/// The sets an episode builds over its whole script: each binding that
/// `builds_set` accepts.
pub fn sets(f: &Fixture) -> usize {
    let (Some(s), Some((rows, _))) = (f.s1b.as_ref(), f.plans.as_ref()) else {
        return 0;
    };
    let requested: Vec<_> = f
        .script
        .iter()
        .filter_map(|l| match &l.op {
            fixture::Op::Request(r) => Some(r.id),
            _ => None,
        })
        .collect();
    s.plans
        .bindings
        .iter()
        .filter(|b| s1b::builds_set(b, rows, |id| requested.contains(id)))
        .count()
}

/// Each kind the script requests, then the ready-set jobs when the episode
/// builds any set.
pub fn needs(f: &Fixture) -> Vec<Need> {
    let mut out: Vec<Need> = Vec::new();
    for l in &f.script {
        if let fixture::Op::Request(r) = &l.op {
            let need = Need {
                job_kind: JobKind::Request,
                kind: Some(r.params.kind()),
            };
            if !out.contains(&need) {
                out.push(need);
            }
        }
    }
    if sets(f) > 0 {
        for job_kind in READY_JOBS {
            out.push(Need {
                job_kind,
                kind: None,
            });
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Run {
    /// Timing evidence: every bound is required.
    Timed,
    /// Semantics only; a fact without its bound earns no credit.
    Diagnostic,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Bounds this timed episode needs and lacks: refused before timing.
    Incomplete(Vec<String>),
    /// Bounds that do not bind to this episode, build or host.
    Invalid(String),
}

/// What a job's remaining work is at a start or resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Remaining {
    Bounded {
        cpu_ns: u64,
        dispatch_ns: u64,
    },
    /// No admitted bound: the fact is `missing_bound`.
    Missing,
    /// The job has polled past its bound; recorded, and its owed defaults kept.
    Overrun,
}

/// The bounds frozen before timing; nothing measured afterwards enters.
#[derive(Debug)]
pub struct Frozen {
    bounds: Vec<Bound>,
    pub missing: Vec<String>,
}

impl Frozen {
    /// Bounds that stand in for the episode's before its bootstrap has any
    /// (S1b design §8): one for each need, so a lookup scans as many rows as
    /// the admitted bounds will. A ready-set job is bounded at its structural
    /// units, a read without limit.
    pub fn placeholder(needs: &[Need]) -> Self {
        let none = Digest([0; 32]);
        let bounds = needs
            .iter()
            .enumerate()
            .map(|(id, n)| Bound {
                id: id as u32,
                job_kind: n.job_kind,
                kind: n.kind,
                input_class: String::new(),
                phase: PHASE.into(),
                max_remaining_units: match n.kind {
                    Some(_) => u64::MAX,
                    None => structural(n.job_kind),
                },
                k: s1b::READY_SET_K.get(),
                k_step_cpu_max_ns: Some(0),
                dispatch_per_step_ns: Some(0),
                remaining_cpu_ns: Some(0),
                dispatch_ns: Some(0),
                interference_ns: None,
                platform_id: String::new(),
                host_id: String::new(),
                build_id: none,
                policy_id: String::new(),
                inventory_digest: none,
                bootstrap_receipt: none,
                target: false,
                status: GateStatus::Passed,
            })
            .collect();
        Self {
            bounds,
            missing: Vec::new(),
        }
    }

    pub fn remaining(&self, need: Need, polls_done: u64) -> Remaining {
        let Some(b) = self.bound(need) else {
            return Remaining::Missing;
        };
        let (Some(per_step), Some(dispatch)) = (b.k_step_cpu_max_ns, b.dispatch_per_step_ns) else {
            return Remaining::Missing;
        };
        // A start or resume promises at least one more poll.
        if polls_done >= b.max_remaining_units {
            return Remaining::Overrun;
        }
        // A read resumes between steps, and each before it polled exactly k,
        // so the polls left take their own steps: no more than the start's,
        // so within the products the bound checked.
        let steps = s1b::steps(b.max_remaining_units - polls_done, b.k);
        Remaining::Bounded {
            cpu_ns: steps * per_step,
            dispatch_ns: steps * dispatch,
        }
    }

    /// The step that delivers a verdict cancelled in flight. The cancel's
    /// abort poll counts among the read's polls, so after j steps of k the
    /// read stands at jk + 1, and where that is its bound `remaining` would
    /// call this step an overrun. It polls nothing: it issues a verdict, part
    /// of what the step ending any read does, so one step of the kind's bound
    /// covers it.
    pub fn cancelled(&self, need: Need) -> Remaining {
        match self.bound(need) {
            Some(Bound {
                k_step_cpu_max_ns: Some(cpu_ns),
                dispatch_per_step_ns: Some(dispatch_ns),
                ..
            }) => Remaining::Bounded {
                cpu_ns: *cpu_ns,
                dispatch_ns: *dispatch_ns,
            },
            _ => Remaining::Missing,
        }
    }

    /// A finished job's check: `Overrun` if it made more polls than its bound.
    pub fn finished(&self, need: Need, polls: u64) -> Remaining {
        match self.bound(need) {
            None => Remaining::Missing,
            Some(b) if polls > b.max_remaining_units => Remaining::Overrun,
            Some(_) => Remaining::Bounded {
                cpu_ns: 0,
                dispatch_ns: 0,
            },
        }
    }

    fn bound(&self, need: Need) -> Option<&Bound> {
        self.bounds
            .iter()
            .find(|b| b.job_kind == need.job_kind && b.kind == need.kind)
    }
}

/// The paced runner's preflight of its loaded episode, reading as it will
/// read: shared, trial recording off, at the episode's policy. The registry
/// digest is the one the loader hashed from the fixture's own registry file,
/// never recomputed, so the bounds bind to the registry the run digests by.
pub fn admit(l: &Loaded, run: Run) -> std::result::Result<Frozen, Refusal> {
    let s = l
        .fixture
        .s1b
        .as_ref()
        .ok_or_else(|| Refusal::Invalid("not an S1b fixture".into()))?;
    let reads = harness::config(&l.fixture, 0, 0, false, Some(s.unit_policy));
    let class = input_class(&l.fixture).map_err(Refusal::Invalid)?;
    let expect = Provenance::here(&reads, l.registry_digest, class);
    preflight(&l.fixture, &expect, run)
}

/// Admits an episode's bounds before timing (S1b design §3.2). A timed
/// episode lacking any bound it needs is refused as incomplete; a
/// diagnostic one runs with those bounds missing.
pub fn preflight(
    f: &Fixture,
    expect: &Provenance,
    run: Run,
) -> std::result::Result<Frozen, Refusal> {
    let s = f
        .s1b
        .as_ref()
        .ok_or_else(|| Refusal::Invalid("not an S1b fixture".into()))?;
    if expect.policy_id != s.unit_policy.id {
        return Err(Refusal::Invalid(format!(
            "the episode steps by {}, not {}",
            s.unit_policy.id, expect.policy_id
        )));
    }
    let class = input_class(f).map_err(Refusal::Invalid)?;
    if expect.input_class != class {
        return Err(Refusal::Invalid(format!(
            "the episode's input class is {class}, not {}",
            expect.input_class
        )));
    }
    let mut missing = Vec::new();
    let rows = match &s.bounds_file {
        None => {
            missing.push("bounds_file".into());
            Vec::new()
        }
        Some((name, rows)) => match rows.first() {
            None => Vec::new(),
            Some(first) => {
                let receipt = f
                    .files
                    .values()
                    .find(|b| sha256(b) == first.bootstrap_receipt)
                    .ok_or_else(|| {
                        Refusal::Invalid(format!(
                            "{name} names receipt {}, which the fixture does not list",
                            to_hex(&first.bootstrap_receipt)
                        ))
                    })?;
                read(&f.files[name], receipt, expect).map_err(Refusal::Invalid)?
            }
        },
    };
    let mut bounds = Vec::new();
    for need in needs(f) {
        match rows.iter().find(|b| {
            b.job_kind == need.job_kind
                && b.kind == need.kind
                && b.phase == PHASE
                && b.status == GateStatus::Passed
                && b.remaining_cpu_ns.is_some()
                && b.dispatch_ns.is_some()
        }) {
            Some(b) => bounds.push(b.clone()),
            None => missing.push(need.to_string()),
        }
    }
    if run == Run::Timed && !missing.is_empty() {
        return Err(Refusal::Incomplete(missing));
    }
    Ok(Frozen { bounds, missing })
}
