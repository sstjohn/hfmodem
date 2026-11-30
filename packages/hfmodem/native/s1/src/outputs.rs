// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::collections::BTreeSet;

use arrayvec::ArrayVec;
use hfmodem_engine::{
    boundary::*,
    p1::{Digests, OutputDigests, TrialRows},
    receive::work,
};
use serde_json::{Value, json};

use sha2::{Digest as _, Sha256};

use crate::digest::{sha256, to_hex};

pub const KINDS: [&str; 7] = [
    "profile", "packet", "control", "grid", "acquire", "timing", "rolling",
];
const OBS: [&str; 8] = [
    "cs",
    "unassigned",
    "search",
    "connect",
    "call_b",
    "packet",
    "fsk",
    "p1_reply",
];

pub fn kind(o: &RxOutputs) -> &'static str {
    match o {
        RxOutputs::Profile { .. } => "profile",
        RxOutputs::Packet { .. } => "packet",
        RxOutputs::Control { .. } => "control",
        RxOutputs::Grid { .. } => "grid",
        RxOutputs::Acquire { .. } => "acquire",
        RxOutputs::Timing(_) => "timing",
        RxOutputs::Rolling(_) => "rolling",
    }
}

pub fn params_kind(p: &RxParams) -> &'static str {
    match p {
        RxParams::Profile => "profile",
        RxParams::Packet => "packet",
        RxParams::Control { .. } => "control",
        RxParams::Grid { .. } => "grid",
        RxParams::Acquire { .. } => "acquire",
        RxParams::Timing { .. } => "timing",
        RxParams::Rolling { .. } => "rolling",
    }
}

fn bits(x: f64) -> String {
    format!("{:016x}", x.to_bits())
}

fn control_json(c: &Control) -> Value {
    json!({"index": c.index, "errors": c.errors, "sense": c.sense})
}

fn packet_json(p: &Packet) -> Value {
    let payload: String = p.payload.iter().map(|b| format!("{b:02x}")).collect();
    json!({"payload": payload, "status": p.status, "header": p.header, "baud": p.baud,
        "inverted": p.inverted, "breakin": p.breakin, "start": p.start,
        "combine_origin_bits": p.combine_origin_bits})
}

fn observation_kind(k: ObservationKind) -> usize {
    match k {
        ObservationKind::Cs => 0,
        ObservationKind::Unassigned => 1,
        ObservationKind::Search => 2,
        ObservationKind::Connect => 3,
        ObservationKind::CallB => 4,
        ObservationKind::Packet => 5,
        ObservationKind::Fsk => 6,
        ObservationKind::P1Reply => 7,
    }
}

pub fn to_json(o: &RxOutputs) -> Value {
    let body = match o {
        RxOutputs::Profile { p1, wide, centres } => json!({
            "p1": p1.iter().copied().map(bits).collect::<Vec<_>>(),
            "wide": wide.iter().copied().map(bits).collect::<Vec<_>>(),
            "centres": centres.iter().copied().map(bits).collect::<Vec<_>>() }),
        RxOutputs::Packet {
            packet,
            ops,
            memory_version,
        } => {
            let ops: Vec<_> = ops
                .iter()
                .map(|op| match op {
                    MemoryOp::Append { baud, copy_id } => json!({"append": {
                    "baud": baud, "copy_id": copy_id}}),
                    MemoryOp::Eviction { baud, copy_id } => json!({"eviction": {
                    "baud": baud, "copy_id": copy_id}}),
                    MemoryOp::Clear => json!({"clear": {}}),
                })
                .collect();
            json!({"packet": packet.as_ref().map(packet_json), "ops": ops,
                "memory_version": memory_version})
        }
        RxOutputs::Control { control, source } => json!({
            "control": control.as_ref().map(control_json),
            "source": source.map(|s| match s {
                ControlSource::Anchor => "anchor", ControlSource::Head => "head"})}),
        RxOutputs::Grid { selected, trials } => json!({"result": selected.as_ref().map(
            |(c, position, excess)| json!({"control": control_json(c),
                "position_s": bits(*position), "excess": bits(*excess)})), "trials": trials}),
        RxOutputs::Acquire { acquired, trials } => json!({"result": acquired.map(|a| json!({
            "control": a.control, "offset_s": bits(a.offset_s), "sense": a.sense})),
            "trials": trials}),
        RxOutputs::Timing(value) => json!({"value": value.map(bits)}),
        RxOutputs::Rolling(observations) => {
            let observations: Vec<_> = observations.iter().map(|o| json!({
                "t_s": bits(o.t_s), "kind": OBS[observation_kind(o.kind)],
                "control": o.control.as_ref().map(control_json), "acquired": o.acquired,
                "connect": o.connect.as_ref().map(|c| json!({
                    "variant": std::str::from_utf8(&c.variant).expect("UTF-8 variant"),
                    "callsign": std::str::from_utf8(&c.callsign).expect("UTF-8 callsign"),
                    "inverted": c.inverted, "offset_hz": bits(c.offset_hz), "errors": c.errors})),
                "packet": o.packet.as_ref().map(packet_json),
                "reply": o.reply.map(|r| json!({"ms": bits(r.ms),
                    "concurrency": bits(r.concurrency), "weaker_db": bits(r.weaker_db)}))
            })).collect();
            json!({"observations": observations})
        }
    };
    json!({kind(o): body})
}

type Result<T> = std::result::Result<T, String>;

fn fields(v: &Value, names: &[&str]) -> Result<()> {
    let o = v.as_object().ok_or("expected object")?;
    if o.len() != names.len() || names.iter().any(|k| !o.contains_key(*k)) {
        return Err("fields differ".into());
    }
    Ok(())
}

fn text(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(|| "expected string".into())
}

fn uint<T: TryFrom<u64>>(v: &Value) -> Result<T> {
    v.as_u64()
        .and_then(|n| n.try_into().ok())
        .ok_or_else(|| "integer range".into())
}

fn boolean(v: &Value) -> Result<bool> {
    v.as_bool().ok_or_else(|| "expected boolean".into())
}

fn optional<T>(v: &Value, read: impl FnOnce(&Value) -> Result<T>) -> Result<Option<T>> {
    if v.is_null() {
        Ok(None)
    } else {
        read(v).map(Some)
    }
}

fn array<T>(v: &Value, max: usize, read: impl Fn(&Value) -> Result<T>) -> Result<Vec<T>> {
    let a = v.as_array().ok_or("expected array")?;
    if a.len() > max {
        return Err("capacity exceeded".into());
    }
    a.iter().map(read).collect()
}

fn fixed<T, const N: usize>(v: Vec<T>) -> Result<ArrayVec<T, N>> {
    let mut out = ArrayVec::new();
    for item in v {
        out.try_push(item)
            .map_err(|_| "capacity exceeded".to_string())?;
    }
    Ok(out)
}

fn hex(v: &Value) -> Result<&str> {
    let s = text(v)?;
    if s.len() % 2 != 0
        || !s
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    {
        return Err("invalid lowercase hex".into());
    }
    Ok(s)
}

fn float(v: &Value) -> Result<f64> {
    let s = hex(v)?;
    if s.len() != 16 {
        return Err("invalid f64 bits".into());
    }
    Ok(f64::from_bits(
        u64::from_str_radix(s, 16).map_err(|e| e.to_string())?,
    ))
}

fn read_control(v: &Value) -> Result<Control> {
    fields(v, &["index", "errors", "sense"])?;
    Ok(Control {
        index: uint(&v["index"])?,
        errors: uint(&v["errors"])?,
        sense: uint(&v["sense"])?,
    })
}

fn read_packet(v: &Value) -> Result<Packet> {
    fields(
        v,
        &[
            "payload",
            "status",
            "header",
            "baud",
            "inverted",
            "breakin",
            "start",
            "combine_origin_bits",
        ],
    )?;
    let s = hex(&v["payload"])?;
    if s.len() > 128 {
        return Err("capacity exceeded".into());
    }
    let payload = fixed(
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>>>()?,
    )?;
    Ok(Packet {
        payload,
        status: uint(&v["status"])?,
        header: uint(&v["header"])?,
        baud: uint(&v["baud"])?,
        inverted: boolean(&v["inverted"])?,
        breakin: boolean(&v["breakin"])?,
        start: optional(&v["start"], |x| {
            x.as_i64().ok_or_else(|| "expected i64".into())
        })?,
        combine_origin_bits: optional(&v["combine_origin_bits"], uint)?,
    })
}

fn read_op(v: &Value) -> Result<MemoryOp> {
    let o = v.as_object().ok_or("expected operation")?;
    if o.len() != 1 {
        return Err("expected one operation".into());
    }
    let (tag, b) = o.iter().next().ok_or("missing operation")?;
    if tag == "clear" {
        fields(b, &[])?;
        return Ok(MemoryOp::Clear);
    }
    fields(b, &["baud", "copy_id"])?;
    let (baud, copy_id) = (uint(&b["baud"])?, uint(&b["copy_id"])?);
    match tag.as_str() {
        "append" => Ok(MemoryOp::Append { baud, copy_id }),
        "eviction" => Ok(MemoryOp::Eviction { baud, copy_id }),
        _ => Err("unknown memory operation".into()),
    }
}

fn read_observation(v: &Value) -> Result<Observation> {
    fields(
        v,
        &[
            "t_s", "kind", "control", "acquired", "connect", "packet", "reply",
        ],
    )?;
    let kind = match text(&v["kind"])? {
        "cs" => ObservationKind::Cs,
        "unassigned" => ObservationKind::Unassigned,
        "search" => ObservationKind::Search,
        "connect" => ObservationKind::Connect,
        "call_b" => ObservationKind::CallB,
        "packet" => ObservationKind::Packet,
        "fsk" => ObservationKind::Fsk,
        "p1_reply" => ObservationKind::P1Reply,
        _ => return Err("unknown observation kind".into()),
    };
    Ok(Observation {
        t_s: float(&v["t_s"])?,
        kind,
        control: optional(&v["control"], read_control)?,
        acquired: boolean(&v["acquired"])?,
        connect: optional(&v["connect"], |c| {
            fields(
                c,
                &["variant", "callsign", "inverted", "offset_hz", "errors"],
            )?;
            Ok(Connect {
                variant: fixed(text(&c["variant"])?.as_bytes().to_vec())?,
                callsign: fixed(text(&c["callsign"])?.as_bytes().to_vec())?,
                inverted: boolean(&c["inverted"])?,
                offset_hz: float(&c["offset_hz"])?,
                errors: uint(&c["errors"])?,
            })
        })?,
        packet: optional(&v["packet"], read_packet)?,
        reply: optional(&v["reply"], |r| {
            fields(r, &["ms", "concurrency", "weaker_db"])?;
            Ok(Reply {
                ms: float(&r["ms"])?,
                concurrency: float(&r["concurrency"])?,
                weaker_db: float(&r["weaker_db"])?,
            })
        })?,
    })
}

pub fn from_json(v: &Value) -> Result<RxOutputs> {
    let o = v.as_object().ok_or("expected outputs object")?;
    if o.len() != 1 {
        return Err("expected one outputs kind".into());
    }
    let (tag, b) = o.iter().next().ok_or("missing outputs kind")?;
    Ok(match tag.as_str() {
        "profile" => {
            fields(b, &["p1", "wide", "centres"])?;
            RxOutputs::Profile {
                p1: array(&b["p1"], PROFILE_FRAMES_MAX, float)?,
                wide: array(&b["wide"], PROFILE_FRAMES_MAX, float)?,
                centres: array(&b["centres"], PROFILE_FRAMES_MAX, float)?,
            }
        }
        "packet" => {
            fields(b, &["packet", "ops", "memory_version"])?;
            RxOutputs::Packet {
                packet: optional(&b["packet"], read_packet)?,
                ops: fixed(array(&b["ops"], 64, read_op)?)?,
                memory_version: uint(&b["memory_version"])?,
            }
        }
        "control" => {
            fields(b, &["control", "source"])?;
            RxOutputs::Control {
                control: optional(&b["control"], read_control)?,
                source: optional(&b["source"], |s| match text(s)? {
                    "anchor" => Ok(ControlSource::Anchor),
                    "head" => Ok(ControlSource::Head),
                    _ => Err("unknown control source".into()),
                })?,
            }
        }
        "grid" => {
            fields(b, &["result", "trials"])?;
            RxOutputs::Grid {
                selected: optional(&b["result"], |r| {
                    fields(r, &["control", "position_s", "excess"])?;
                    Ok((
                        read_control(&r["control"])?,
                        float(&r["position_s"])?,
                        float(&r["excess"])?,
                    ))
                })?,
                trials: uint(&b["trials"])?,
            }
        }
        "acquire" => {
            fields(b, &["result", "trials"])?;
            RxOutputs::Acquire {
                acquired: optional(&b["result"], |r| {
                    fields(r, &["control", "offset_s", "sense"])?;
                    Ok(Acquired {
                        control: uint(&r["control"])?,
                        offset_s: float(&r["offset_s"])?,
                        sense: uint(&r["sense"])?,
                    })
                })?,
                trials: uint(&b["trials"])?,
            }
        }
        "timing" => {
            fields(b, &["value"])?;
            RxOutputs::Timing(optional(&b["value"], float)?)
        }
        "rolling" => {
            fields(b, &["observations"])?;
            RxOutputs::Rolling(array(
                &b["observations"],
                OBSERVATIONS_MAX,
                read_observation,
            )?)
        }
        _ => return Err("unknown outputs kind".into()),
    })
}

#[derive(Clone, Debug, Default)]
pub struct Bounded(BTreeSet<String>);

impl Bounded {
    pub fn none() -> Self {
        Self::default()
    }

    pub fn from_registry(registry: &Value) -> Result<Self> {
        let paths = registry
            .get("paths")
            .and_then(Value::as_object)
            .ok_or("registry paths")?;
        let mut bounded = BTreeSet::new();
        for (path, entry) in paths {
            let comparator = entry
                .get("comparator")
                .and_then(Value::as_object)
                .ok_or("invalid comparator")?;
            if !comparator.contains_key("exact") {
                bounded.insert(path.clone());
            }
        }
        Ok(Self(bounded))
    }
}

/// Bytes a verdict digests between checkpoints (S1b design §2.3).
const DIGEST_CHUNK: usize = 4096;

struct Encoder<'a> {
    out: &'a mut Vec<u8>,
    bounded: &'a Bounded,
    /// When set, `out` streams into it a chunk at a time.
    hash: Option<Sha256>,
}

impl Encoder<'_> {
    /// Hashes a full chunk and ends the poll; a whole encoding never waits.
    async fn boundary(&mut self) {
        if let Some(h) = &mut self.hash
            && self.out.len() >= DIGEST_CHUNK
        {
            h.update(&self.out);
            self.out.clear();
            work::checkpoint().await;
        }
    }
    fn kept(&self, path: &str) -> bool {
        !self.bounded.0.contains(path)
    }
    fn byte(&mut self, x: u8) {
        self.out.push(x);
    }
    fn u32(&mut self, x: u32) {
        self.out.extend_from_slice(&x.to_le_bytes());
    }
    fn blob(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.out.extend_from_slice(b);
    }
    fn f64(&mut self, path: &str, x: f64) {
        if self.kept(path) {
            self.out.extend_from_slice(&x.to_le_bytes());
        }
    }
    fn opt<T>(&mut self, x: Option<T>, body: impl FnOnce(&mut Self, T)) {
        self.byte(u8::from(x.is_some()));
        if let Some(x) = x {
            body(self, x);
        }
    }
    fn control(&mut self, c: &Control) {
        self.out.extend_from_slice(&[c.index, c.errors, c.sense]);
    }
    fn packet(&mut self, p: &Packet) {
        self.blob(&p.payload);
        self.out.extend_from_slice(&[p.status, p.header]);
        self.out.extend_from_slice(&p.baud.to_le_bytes());
        self.out
            .extend_from_slice(&[u8::from(p.inverted), u8::from(p.breakin)]);
        self.opt(p.start, |e, x| e.out.extend_from_slice(&x.to_le_bytes()));
        self.opt(p.combine_origin_bits, |e, x| e.byte(x));
    }
}

pub fn encode(o: &RxOutputs, bounded: &Bounded) -> Vec<u8> {
    let mut out = Vec::new();
    let mut e = Encoder {
        out: &mut out,
        bounded,
        hash: None,
    };
    work::complete(encode_into(&mut e, o));
    out
}

/// The canonical bytes' SHA-256, hashed a chunk a poll through `buffer`.
async fn digest(o: &RxOutputs, bounded: &Bounded, buffer: &mut Vec<u8>) -> Digest {
    // The buffer stays the digester's, so an abort mid-hash keeps its capacity.
    buffer.clear();
    let mut e = Encoder {
        out: buffer,
        bounded,
        hash: Some(Sha256::new()),
    };
    encode_into(&mut e, o).await;
    let mut h = e.hash.take().unwrap();
    h.update(&e.out);
    e.out.clear();
    Digest(h.finalize().into())
}

async fn encode_into(e: &mut Encoder<'_>, o: &RxOutputs) {
    e.byte(
        KINDS
            .iter()
            .position(|k| *k == kind(o))
            .expect("outputs kind") as u8,
    );
    match o {
        RxOutputs::Profile { p1, wide, centres } => {
            for (path, values) in [
                ("Profile.p1", p1),
                ("Profile.wide", wide),
                ("Profile.centres", centres),
            ] {
                e.u32(values.len() as u32);
                if !e.kept(path) {
                    continue;
                }
                for &x in values {
                    e.out.extend_from_slice(&x.to_le_bytes());
                    e.boundary().await;
                }
            }
        }
        RxOutputs::Packet {
            packet,
            ops,
            memory_version,
        } => {
            e.opt(packet.as_ref(), |e, p| e.packet(p));
            e.u32(ops.len() as u32);
            for op in ops {
                let (tag, pair) = match *op {
                    MemoryOp::Append { baud, copy_id } => (0, Some((baud, copy_id))),
                    MemoryOp::Eviction { baud, copy_id } => (1, Some((baud, copy_id))),
                    MemoryOp::Clear => (2, None),
                };
                e.byte(tag);
                if let Some((baud, copy_id)) = pair {
                    e.out.extend_from_slice(&baud.to_le_bytes());
                    e.out.extend_from_slice(&copy_id.to_le_bytes());
                }
            }
            e.out.extend_from_slice(&memory_version.to_le_bytes());
        }
        RxOutputs::Control { control, source } => {
            e.opt(control.as_ref(), |e, c| e.control(c));
            e.opt(*source, |e, s| {
                e.byte(match s {
                    ControlSource::Anchor => 0,
                    ControlSource::Head => 1,
                })
            });
        }
        RxOutputs::Grid { selected, trials } => {
            e.opt(selected.as_ref(), |e, (c, position, excess)| {
                e.control(c);
                e.f64("Grid.position_s", *position);
                e.f64("Grid.excess", *excess);
            });
            e.u32(*trials);
        }
        RxOutputs::Acquire { acquired, trials } => {
            e.opt(*acquired, |e, a| {
                e.u32(a.control);
                e.f64("Acquire.offset_s", a.offset_s);
                e.byte(a.sense);
            });
            e.u32(*trials);
        }
        RxOutputs::Timing(value) => e.opt(*value, |e, x| e.f64("Timing", x)),
        RxOutputs::Rolling(observations) => {
            e.u32(observations.len() as u32);
            for o in observations {
                e.f64("Observation.t_s", o.t_s);
                e.byte(observation_kind(o.kind) as u8);
                e.opt(o.control.as_ref(), |e, c| e.control(c));
                e.byte(u8::from(o.acquired));
                e.opt(o.connect.as_ref(), |e, c| {
                    e.blob(&c.variant);
                    e.blob(&c.callsign);
                    e.byte(u8::from(c.inverted));
                    e.f64("Connect.offset_hz", c.offset_hz);
                    e.byte(c.errors);
                });
                e.opt(o.packet.as_ref(), |e, p| e.packet(p));
                e.opt(o.reply, |e, r| {
                    e.f64("Reply.ms", r.ms);
                    e.f64("Reply.concurrency", r.concurrency);
                    e.f64("Reply.weaker_db", r.weaker_db);
                });
                e.boundary().await;
            }
        }
    }
}

const ROW_BYTES: usize = 18;

fn row_bytes(row: &TrialRow) -> [u8; ROW_BYTES] {
    let k = row.key;
    let mut b = [0u8; ROW_BYTES];
    b[0] = k.pass;
    b[1..3].copy_from_slice(&k.baud.to_le_bytes());
    b[3..7].copy_from_slice(&k.onset.to_le_bytes());
    b[7] = k.polarity;
    b[8..16].copy_from_slice(&k.start.to_le_bytes());
    b[16] = row.reasons;
    b[17] = match row.selection {
        TrialSelection::Selected => 0,
        TrialSelection::DiscardedAfterFirst => 1,
        TrialSelection::Rejected => 2,
    };
    b
}

/// Streamed into the hash: a read's tens of thousands of rows allocate nothing.
pub fn trial_digest(rows: &[TrialRow]) -> Digest {
    let mut h = Sha256::new();
    h.update((rows.len() as u32).to_le_bytes());
    for row in rows {
        h.update(row_bytes(row));
    }
    Digest(h.finalize().into())
}

/// [`trial_digest`] of the rows a read lends, a chunk a poll.
async fn trial_digest_work(rows: &TrialRows) -> Digest {
    let mut h = Sha256::new();
    h.update((rows.len() as u32).to_le_bytes());
    let chunk = DIGEST_CHUNK / ROW_BYTES;
    for at in (0..rows.len()).step_by(chunk) {
        rows.read(at..(at + chunk).min(rows.len()), |rows| {
            rows.iter().for_each(|row| h.update(row_bytes(row)))
        });
        work::checkpoint().await;
    }
    Digest(h.finalize().into())
}

pub struct Digester {
    bounded: Bounded,
    buffer: Vec<u8>,
}

impl Digester {
    pub fn new(bounded: Bounded) -> Self {
        Self {
            bounded,
            // A chunk and the largest item that can overrun it.
            buffer: Vec::with_capacity(2 * DIGEST_CHUNK),
        }
    }
}

impl OutputDigests for Digester {
    async fn digests(&mut self, outputs: Option<&RxOutputs>, trials: TrialRows) -> Digests {
        let (decision, bits) = match outputs {
            Some(o) => (
                digest(o, &self.bounded, &mut self.buffer).await,
                digest(o, &Bounded::none(), &mut self.buffer).await,
            ),
            None => (sha256(b""), sha256(b"")),
        };
        Digests {
            decision,
            bits,
            trials: trial_digest_work(&trials).await,
        }
    }
}

pub fn verdict_json(v: &RxVerdict, kind: &str, outputs: Option<&RxOutputs>) -> Value {
    let status = match v.status {
        RxStatus::Complete => json!({"complete": {}}),
        RxStatus::Incomplete { missing } => json!({"incomplete": {
            "missing": [missing.begin(), missing.end()]}}),
        RxStatus::Stale => json!({"stale": {}}),
        RxStatus::Cancelled => json!({"cancelled": {}}),
    };
    let selected: Vec<_> = v
        .selected
        .iter()
        .map(|k| {
            json!({"pass": k.pass, "baud": k.baud,
        "onset": k.onset, "polarity": k.polarity, "start": k.start})
        })
        .collect();
    json!({"bits_digest": to_hex(&v.bits_digest), "decision_digest": to_hex(&v.decision_digest),
        "id": {"connect_gen": v.id.connect_gen(), "ordinal": v.id.ordinal()}, "kind": kind,
        "outputs": outputs.map(to_json), "selected": selected, "status": status,
        "support": [v.support.begin(), v.support.end()],
        "trials": {"count": v.trials.count, "digest": to_hex(&v.trials.digest)}})
}
