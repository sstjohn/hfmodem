// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use hfmodem_engine::boundary::*;
use serde_json::{Value, json};

use crate::{
    digest::{from_hex, sha256, to_hex},
    fake::{self, capture, clock, key, output},
};

pub mod checks;
pub mod faults;
pub mod s1b;

type Result<T> = std::result::Result<T, FixtureError>;
pub type Plans = (Vec<PlanRow>, Vec<(OpportunityId, u32, Capsule)>);

#[derive(Debug, PartialEq)]
pub enum FixtureError {
    Float,
    NotCanonical { file: String },
    Malformed { file: String, what: String },
    Capacity,
    Seq(SeqFault),
    Order { seq: u64 },
    DuplicateFault(u32),
    IdMismatch,
    DigestMismatch { name: String },
    LengthMismatch { name: String },
    DataMismatch { name: String },
    Unlisted(String),
    Io(String),
}

impl From<std::io::Error> for FixtureError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(format!("{:?}: {e}", e.kind()))
    }
}

pub fn canonical(v: &Value) -> Result<String> {
    refuse_floats(v)?;
    serde_json::to_string(v).map_err(|e| FixtureError::Malformed {
        file: String::new(),
        what: e.to_string(),
    })
}

fn refuse_floats(v: &Value) -> Result<()> {
    match v {
        Value::Number(n) if n.is_f64() => return Err(FixtureError::Float),
        Value::Array(a) => {
            for v in a {
                refuse_floats(v)?;
            }
        }
        Value::Object(o) => {
            for v in o.values() {
                refuse_floats(v)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Read<'a> {
    file: &'a str,
}

impl Read<'_> {
    fn bad(&self, what: &str) -> FixtureError {
        FixtureError::Malformed {
            file: self.file.into(),
            what: what.into(),
        }
    }

    fn get<'a>(&self, v: &'a Value, k: &str) -> Result<&'a Value> {
        v.as_object()
            .and_then(|o| o.get(k))
            .ok_or_else(|| self.bad(k))
    }

    fn string<'a>(&self, v: &'a Value) -> Result<&'a str> {
        v.as_str().ok_or_else(|| self.bad("string"))
    }

    fn array<'a>(&self, v: &'a Value) -> Result<&'a [Value]> {
        v.as_array()
            .map(Vec::as_slice)
            .ok_or_else(|| self.bad("array"))
    }

    fn boolean(&self, v: &Value) -> Result<bool> {
        v.as_bool().ok_or_else(|| self.bad("boolean"))
    }

    fn unsigned(&self, v: &Value) -> Result<u64> {
        v.as_u64().ok_or_else(|| self.bad("u64"))
    }

    fn signed(&self, v: &Value) -> Result<i64> {
        v.as_i64().ok_or_else(|| self.bad("i64"))
    }

    fn nonnegative(&self, v: &Value) -> Result<i64> {
        Some(self.signed(v)?)
            .filter(|&n| n >= 0)
            .ok_or_else(|| self.bad("negative duration"))
    }

    fn frames(&self, v: &Value) -> Result<u32> {
        Some(self.u32(v)?)
            .filter(|&n| n > 0)
            .ok_or_else(|| self.bad("zero-frame block"))
    }

    fn u32(&self, v: &Value) -> Result<u32> {
        self.unsigned(v)?.try_into().map_err(|_| self.bad("u32"))
    }

    fn u8(&self, v: &Value) -> Result<u8> {
        self.unsigned(v)?.try_into().map_err(|_| self.bad("u8"))
    }

    fn i32(&self, v: &Value) -> Result<i32> {
        self.signed(v)?.try_into().map_err(|_| self.bad("i32"))
    }

    fn hex<'a>(&self, v: &'a Value, len: usize) -> Result<&'a str> {
        let s = self.string(v)?;
        if s.len() != len
            || !s
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        {
            return Err(self.bad("lowercase hex"));
        }
        Ok(s)
    }

    fn float(&self, v: &Value) -> Result<f64> {
        Ok(f64::from_bits(
            u64::from_str_radix(self.hex(v, 16)?, 16).map_err(|_| self.bad("f64 bits"))?,
        ))
    }

    fn session(&self, v: &Value) -> Result<u128> {
        u128::from_str_radix(self.hex(v, 32)?, 16).map_err(|_| self.bad("session_id"))
    }

    fn digest(&self, v: &Value) -> Result<Digest> {
        from_hex(self.string(v)?).ok_or_else(|| self.bad("digest"))
    }

    fn pair<'a>(&self, v: &'a Value) -> Result<&'a [Value]> {
        let a = self.array(v)?;
        if a.len() != 2 {
            return Err(self.bad("pair"));
        }
        Ok(a)
    }

    fn rational(&self, v: &Value) -> Result<Rational> {
        let a = self.pair(v)?;
        let (n, d) = (self.signed(&a[0])?, self.u32(&a[1])?);
        let r = Rational::new(n, d).map_err(|_| self.bad("rational"))?;
        if (r.num(), r.den()) != (n, d) {
            return Err(self.bad("unreduced rational"));
        }
        Ok(r)
    }

    fn range(&self, v: &Value) -> Result<SampleRange> {
        let a = self.pair(v)?;
        SampleRange::new(self.signed(&a[0])?, self.signed(&a[1])?).map_err(|_| self.bad("range"))
    }

    fn id(&self, v: &Value) -> Result<RequestId> {
        Ok(RequestId::new(
            self.u32(self.get(v, "connect_gen")?)?,
            self.u32(self.get(v, "ordinal")?)?,
        ))
    }

    fn opportunity(&self, v: &Value) -> Result<OpportunityId> {
        Ok(OpportunityId {
            session_id: self.session(self.get(v, "session_id")?)?,
            grid_epoch: self.u32(self.get(v, "grid_epoch")?)?,
            raster_index: self.signed(self.get(v, "raster_index")?)?,
            subslot: self.u8(self.get(v, "subslot")?)?,
            direction: self.u8(self.get(v, "direction")?)?,
        })
    }

    fn tag<'a>(&self, v: &'a Value) -> Result<(&'a str, &'a Value)> {
        let o = v.as_object().ok_or_else(|| self.bad("tagged object"))?;
        if o.len() != 1 {
            return Err(self.bad("one tag required"));
        }
        let (tag, fields) = o.iter().next().unwrap();
        if !fields.is_object() {
            return Err(self.bad("tag fields"));
        }
        Ok((tag, fields))
    }

    fn unit(&self, v: &Value) -> Result<()> {
        if v.as_object().is_some_and(|o| o.is_empty()) {
            Ok(())
        } else {
            Err(self.bad("unit fields"))
        }
    }

    fn params(&self, v: &Value) -> Result<RxParams> {
        let (tag, f) = self.tag(v)?;
        Ok(match tag {
            "rolling" => {
                let s = self.string(self.get(f, "mycall")?)?;
                if s.len() > 16 {
                    return Err(FixtureError::Capacity);
                }
                if !s.is_ascii() {
                    return Err(self.bad("ASCII mycall"));
                }
                RxParams::Rolling {
                    acquiring: self.boolean(self.get(f, "acquiring")?)?,
                    linked: self.boolean(self.get(f, "linked")?)?,
                    mycall: s.bytes().collect(),
                    strict: self.boolean(self.get(f, "strict")?)?,
                    cs_max_errors: self.u32(self.get(f, "cs_max_errors")?)?,
                }
            }
            "packet" => {
                self.unit(f)?;
                RxParams::Packet
            }
            "profile" => {
                self.unit(f)?;
                RxParams::Profile
            }
            "control" => RxParams::Control {
                at_s: self.float(self.get(f, "at_s")?)?,
            },
            "timing" => RxParams::Timing {
                at_s: self.float(self.get(f, "at_s")?)?,
            },
            "grid" => {
                let a = self.array(self.get(f, "positions_s")?)?;
                if a.len() > 64 {
                    return Err(FixtureError::Capacity);
                }
                RxParams::Grid {
                    since_tx: self.signed(self.get(f, "since_tx")?)?,
                    positions_s: a
                        .iter()
                        .map(|v| self.float(v))
                        .collect::<Result<arrayvec::ArrayVec<_, 64>>>()?,
                    threshold: self.float(self.get(f, "threshold")?)?,
                }
            }
            "acquire" => RxParams::Acquire {
                at_s: self.float(self.get(f, "at_s")?)?,
                duration_s: self.float(self.get(f, "duration_s")?)?,
                span_s: self.float(self.get(f, "span_s")?)?,
            },
            _ => return Err(self.bad("RxParams tag")),
        })
    }

    fn request(&self, v: &Value) -> Result<RxRequest> {
        let c = self.get(v, "common")?;
        let f = self.pair(self.get(c, "frequencies")?)?;
        Ok(RxRequest {
            id: self.id(self.get(v, "id")?)?,
            support: self.range(self.get(v, "support")?)?,
            valid: self.range(self.get(v, "valid")?)?,
            release_sample: self.signed(self.get(v, "release_sample")?)?,
            cutoff_sample: self.signed(self.get(v, "cutoff_sample")?)?,
            common: Common {
                duration_s: self.float(self.get(c, "duration_s")?)?,
                acquire_hop_s: self.float(self.get(c, "acquire_hop_s")?)?,
                acquire_span_s: self.float(self.get(c, "acquire_span_s")?)?,
                frequencies: [self.rational(&f[0])?, self.rational(&f[1])?],
            },
            params: self.params(self.get(v, "params")?)?,
        })
    }

    fn fault(&self, target: &str, v: &Value) -> Result<fake::Fault> {
        let (tag, f) = self.tag(v)?;
        Ok(match (target, tag) {
            ("clock", "drift") => fake::Fault::Clock(clock::Fault::Drift {
                ppm: self.rational(self.get(f, "ppm")?)?,
            }),
            ("clock", "future_stamp") => fake::Fault::Clock(clock::Fault::FutureStamp {
                ns: self.signed(self.get(f, "ns")?)?,
            }),
            ("clock", "uncertainty") => fake::Fault::Clock(clock::Fault::Uncertainty {
                ns: self.u32(self.get(f, "ns")?)?,
            }),
            ("clock", "epoch_change") => {
                self.unit(f)?;
                fake::Fault::Clock(clock::Fault::EpochChange)
            }
            ("clock", "suspend") => fake::Fault::Clock(clock::Fault::Suspend {
                host_ns: self.nonnegative(self.get(f, "host_ns")?)?,
            }),
            ("capture", "blocks") => {
                let frames = self.array(self.get(f, "frames")?)?;
                if frames.is_empty() {
                    return Err(self.bad("empty blocks"));
                }
                fake::Fault::Capture(capture::Fault::Blocks {
                    frames: frames
                        .iter()
                        .map(|v| self.frames(v))
                        .collect::<Result<_>>()?,
                })
            }
            ("capture", "delay") => fake::Fault::Capture(capture::Fault::Delay {
                block_seq: self.unsigned(self.get(f, "block_seq")?)?,
                ns: self.nonnegative(self.get(f, "ns")?)?,
            }),
            ("capture", "overwrite") => fake::Fault::Capture(capture::Fault::Overwrite {
                range: self.range(self.get(f, "range")?)?,
            }),
            ("capture", "unknown_gap") => fake::Fault::Capture(capture::Fault::UnknownGap {
                lost: self.u32(self.get(f, "lost")?)?,
                uncertainty_samples: self.unsigned(self.get(f, "uncertainty_samples")?)?,
            }),
            ("capture", "eof") => fake::Fault::Capture(capture::Fault::Eof {
                final_sample: self.signed(self.get(f, "final_sample")?)?,
            }),
            ("output", "underrun") => fake::Fault::Output(output::Fault::Underrun {
                at: self.signed(self.get(f, "at")?)?,
            }),
            ("output", "short_write") => fake::Fault::Output(output::Fault::ShortWrite {
                frames: self.u32(self.get(f, "frames")?)?,
            }),
            ("output", "mapping_loss") => {
                self.unit(f)?;
                fake::Fault::Output(output::Fault::MappingLoss)
            }
            ("output", "latency") => fake::Fault::Output(output::Fault::Latency {
                ns: self.nonnegative(self.get(f, "ns")?)?,
            }),
            ("output", "endpoint_death") => {
                self.unit(f)?;
                fake::Fault::Output(output::Fault::EndpointDeath)
            }
            ("key", "drop_ack") => {
                self.unit(f)?;
                fake::Fault::Key(key::Fault::DropAck)
            }
            ("key", "delay_ack") => fake::Fault::Key(key::Fault::DelayAck {
                until: MonoNs(self.signed(self.get(f, "until")?)?),
            }),
            ("key", "reorder_ack") => {
                self.unit(f)?;
                fake::Fault::Key(key::Fault::ReorderAck)
            }
            ("key", "refuse") => {
                self.unit(f)?;
                fake::Fault::Key(key::Fault::Refuse)
            }
            ("key", "block") => {
                self.unit(f)?;
                fake::Fault::Key(key::Fault::Block)
            }
            _ => return Err(self.bad("fault target/tag")),
        })
    }

    fn script(&self, v: &Value) -> Result<ScriptLine> {
        let (tag, f) = self.tag(self.get(v, "op")?)?;
        let op = match tag {
            "block" => Op::Block {
                frames: self.frames(self.get(f, "frames")?)?,
            },
            "request" => Op::Request(self.request(f)?),
            "commit" => Op::Commit(self.id(self.get(f, "id")?)?),
            "cancel" => Op::Cancel(self.id(self.get(f, "id")?)?),
            "clear_memory" => {
                self.unit(f)?;
                Op::ClearMemory
            }
            "reset" => Op::Reset {
                connect_gen: self.u32(self.get(f, "connect_gen")?)?,
                start: self.signed(self.get(f, "start")?)?,
            },
            "u_op" => Op::UOp {
                name: self.string(self.get(f, "name")?)?.into(),
                support: self.range(self.get(f, "support")?)?,
            },
            "fault" => Op::Fault {
                fault_id: self.u32(self.get(f, "fault_id")?)?,
                fault: self.fault(self.string(self.get(f, "target")?)?, self.get(f, "fault")?)?,
            },
            "host_ns" => Op::HostNs(MonoNs(self.signed(self.get(f, "ns")?)?)),
            "eof" => Op::Eof {
                final_sample: self.signed(self.get(f, "final_sample")?)?,
            },
            _ => return Err(self.bad("op tag")),
        };
        Ok(ScriptLine {
            seq: self.unsigned(self.get(v, "seq")?)?,
            at_sample: self.signed(self.get(v, "at_sample")?)?,
            op,
        })
    }
}

fn bits(x: f64) -> Value {
    json!(format!("{:016x}", x.to_bits()))
}

fn rat(r: Rational) -> Value {
    json!([r.num(), r.den()])
}

fn range(r: SampleRange) -> Value {
    json!([r.begin(), r.end()])
}

fn id(r: RequestId) -> Value {
    json!({"connect_gen":r.connect_gen(),"ordinal":r.ordinal()})
}

fn opportunity(o: OpportunityId) -> Value {
    json!({
        "session_id": format!("{:032x}", o.session_id),
        "grid_epoch": o.grid_epoch,
        "raster_index": o.raster_index,
        "subslot": o.subslot,
        "direction": o.direction,
    })
}

fn params(p: &RxParams) -> Result<Value> {
    Ok(match p {
        RxParams::Rolling {
            acquiring,
            linked,
            mycall,
            strict,
            cs_max_errors,
        } => {
            if !mycall.is_ascii() {
                return Err(Read {
                    file: "script.jsonl",
                }
                .bad("ASCII mycall"));
            }
            json!({"rolling": {
                "acquiring": acquiring,
                "linked": linked,
                "mycall": std::str::from_utf8(mycall).unwrap(),
                "strict": strict,
                "cs_max_errors": cs_max_errors,
            }})
        }
        RxParams::Packet => json!({"packet":{}}),
        RxParams::Profile => json!({"profile":{}}),
        RxParams::Control { at_s } => json!({"control":{"at_s":bits(*at_s)}}),
        RxParams::Timing { at_s } => json!({"timing":{"at_s":bits(*at_s)}}),
        RxParams::Grid {
            since_tx,
            positions_s,
            threshold,
        } => {
            json!({"grid": {
                "since_tx": since_tx,
                "positions_s": positions_s.iter().map(|x| bits(*x)).collect::<Vec<_>>(),
                "threshold": bits(*threshold),
            }})
        }
        RxParams::Acquire {
            at_s,
            duration_s,
            span_s,
        } => {
            json!({"acquire": {
                "at_s": bits(*at_s),
                "duration_s": bits(*duration_s),
                "span_s": bits(*span_s),
            }})
        }
    })
}

fn request(r: &RxRequest) -> Result<Value> {
    Ok(json!({
        "id": id(r.id),
        "support": range(r.support),
        "valid": range(r.valid),
        "release_sample": r.release_sample,
        "cutoff_sample": r.cutoff_sample,
        "common": {
            "duration_s": bits(r.common.duration_s),
            "acquire_hop_s": bits(r.common.acquire_hop_s),
            "acquire_span_s": bits(r.common.acquire_span_s),
            "frequencies": r.common.frequencies.map(rat),
        },
        "params": params(&r.params)?,
    }))
}

fn fault(f: &fake::Fault) -> (&'static str, Value) {
    match f {
        fake::Fault::Clock(f) => (
            "clock",
            match *f {
                clock::Fault::Drift { ppm } => json!({"drift":{"ppm":rat(ppm)}}),
                clock::Fault::FutureStamp { ns } => json!({"future_stamp":{"ns":ns}}),
                clock::Fault::Uncertainty { ns } => json!({"uncertainty":{"ns":ns}}),
                clock::Fault::EpochChange => json!({"epoch_change":{}}),
                clock::Fault::Suspend { host_ns } => json!({"suspend":{"host_ns":host_ns}}),
            },
        ),
        fake::Fault::Capture(f) => (
            "capture",
            match f {
                capture::Fault::Blocks { frames } => json!({"blocks":{"frames":frames}}),
                capture::Fault::Delay { block_seq, ns } => {
                    json!({"delay":{"block_seq":block_seq,"ns":ns}})
                }
                capture::Fault::Overwrite { range: r } => json!({"overwrite":{"range":range(*r)}}),
                capture::Fault::UnknownGap {
                    lost,
                    uncertainty_samples,
                } => json!({"unknown_gap":{"lost":lost,"uncertainty_samples":uncertainty_samples}}),
                capture::Fault::Eof { final_sample } => {
                    json!({"eof":{"final_sample":final_sample}})
                }
            },
        ),
        fake::Fault::Output(f) => (
            "output",
            match *f {
                output::Fault::Underrun { at } => json!({"underrun":{"at":at}}),
                output::Fault::ShortWrite { frames } => json!({"short_write":{"frames":frames}}),
                output::Fault::MappingLoss => json!({"mapping_loss":{}}),
                output::Fault::Latency { ns } => json!({"latency":{"ns":ns}}),
                output::Fault::EndpointDeath => json!({"endpoint_death":{}}),
            },
        ),
        fake::Fault::Key(f) => (
            "key",
            match *f {
                key::Fault::DropAck => json!({"drop_ack":{}}),
                key::Fault::DelayAck { until } => json!({"delay_ack":{"until":until.0}}),
                key::Fault::ReorderAck => json!({"reorder_ack":{}}),
                key::Fault::Refuse => json!({"refuse":{}}),
                key::Fault::Block => json!({"block":{}}),
            },
        ),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScriptLine {
    pub seq: u64,
    pub at_sample: i64,
    pub op: Op,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Block { frames: u32 },
    Request(RxRequest),
    Commit(RequestId),
    Cancel(RequestId),
    ClearMemory,
    Reset { connect_gen: u32, start: i64 },
    UOp { name: String, support: SampleRange },
    Fault { fault_id: u32, fault: fake::Fault },
    HostNs(MonoNs),
    Eof { final_sample: i64 },
}

fn encode_lines(values: impl IntoIterator<Item = Value>) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for v in values {
        bytes.extend_from_slice(canonical(&v)?.as_bytes());
        bytes.push(b'\n');
    }
    Ok(bytes)
}

fn parse(bytes: &[u8], file: &str) -> Result<Value> {
    let r = Read { file };
    let v: Value = serde_json::from_slice(bytes).map_err(|e| r.bad(&e.to_string()))?;
    if canonical(&v)?.as_bytes() != bytes {
        return Err(FixtureError::NotCanonical { file: file.into() });
    }
    Ok(v)
}

fn lines(bytes: &[u8], file: &str) -> Result<Vec<Value>> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if !bytes.ends_with(b"\n") {
        return Err(FixtureError::NotCanonical { file: file.into() });
    }
    bytes[..bytes.len() - 1]
        .split(|b| *b == b'\n')
        .map(|b| {
            if b.is_empty() {
                return Err(FixtureError::NotCanonical { file: file.into() });
            }
            parse(b, file)
        })
        .collect()
}

pub fn encode_script(lines: &[ScriptLine]) -> Result<Vec<u8>> {
    encode_lines(
        lines
            .iter()
            .map(|l| {
                let op = match &l.op {
                    Op::Block { frames } => json!({"block":{"frames":frames}}),
                    Op::Request(r) => json!({"request":request(r)?}),
                    Op::Commit(r) => json!({"commit":{"id":id(*r)}}),
                    Op::Cancel(r) => json!({"cancel":{"id":id(*r)}}),
                    Op::ClearMemory => json!({"clear_memory":{}}),
                    Op::Reset { connect_gen, start } => {
                        json!({"reset":{"connect_gen":connect_gen,"start":start}})
                    }
                    Op::UOp { name, support } => {
                        json!({"u_op":{"name":name,"support":range(*support)}})
                    }
                    Op::Fault { fault_id, fault: f } => {
                        let (target, f) = fault(f);
                        json!({"fault":{"fault_id":fault_id,"target":target,"fault":f}})
                    }
                    Op::HostNs(ns) => json!({"host_ns":{"ns":ns.0}}),
                    Op::Eof { final_sample } => json!({"eof":{"final_sample":final_sample}}),
                };
                Ok(json!({"seq":l.seq,"at_sample":l.at_sample,"op":op}))
            })
            .collect::<Result<Vec<_>>>()?,
    )
}

pub fn decode_script(bytes: &[u8]) -> Result<Vec<ScriptLine>> {
    let r = Read {
        file: "script.jsonl",
    };
    let mut seq = Sequence::default();
    let mut previous = None;
    let mut faults = BTreeSet::new();
    let mut out = Vec::new();
    for v in lines(bytes, r.file)? {
        // Ordering failures take precedence over operation decoding.
        let n = r.unsigned(r.get(&v, "seq")?)?;
        seq.accept(n).map_err(FixtureError::Seq)?;
        let at = r.signed(r.get(&v, "at_sample")?)?;
        if previous.is_some_and(|p| at < p) {
            return Err(FixtureError::Order { seq: n });
        }
        previous = Some(at);
        let l = r.script(&v)?;
        if let Op::Fault { fault_id, .. } = l.op {
            if !faults.insert(fault_id) {
                return Err(FixtureError::DuplicateFault(fault_id));
            }
        }
        out.push(l);
    }
    Ok(out)
}

pub fn encode_plans(
    rows: &[PlanRow],
    capsules: &[(OpportunityId, u32, Capsule)],
) -> Result<Vec<u8>> {
    let rows = rows.iter().map(|r| {
        json!({"row": {
            "plan_id": r.plan_id,
            "opportunity_id": opportunity(r.opportunity_id),
            "path_id": r.path_id,
            "predicate": r.predicate,
            "required_request": id(r.required_request),
            "required_decision": to_hex(&r.required_decision),
            "waveform": to_hex(&r.waveform.0),
            "frames": r.frames,
            "transition_id": r.transition_id,
            "credit_delta": r.credit_delta,
            "next_default": r.next_default,
        }})
    });
    let capsules = capsules.iter().map(|(o, p, c)| {
        json!({"capsule": {
            "opportunity_id": opportunity(*o),
            "path_id": p,
            "capsule": {
                "capsule_id": c.capsule_id,
                "waveform": to_hex(&c.waveform.0),
                "frames": c.frames,
                "max_key_samples": c.max_key_samples,
            },
        }})
    });
    encode_lines(rows.chain(capsules))
}

pub fn decode_plans(bytes: &[u8]) -> Result<Plans> {
    let r = Read {
        file: "plans.jsonl",
    };
    let mut plans = (Vec::new(), Vec::new());
    for v in lines(bytes, r.file)? {
        let (tag, f) = r.tag(&v)?;
        if !plan_line(&r, tag, f, &mut plans)? {
            return Err(r.bad("plan tag"));
        }
    }
    Ok(plans)
}

/// One landed `row` or `capsule` line; false for any other tag.
fn plan_line(r: &Read, tag: &str, f: &Value, (rows, capsules): &mut Plans) -> Result<bool> {
    match tag {
        "row" => rows.push(PlanRow {
            plan_id: r.unsigned(r.get(f, "plan_id")?)?,
            opportunity_id: r.opportunity(r.get(f, "opportunity_id")?)?,
            path_id: r.u32(r.get(f, "path_id")?)?,
            predicate: r.u32(r.get(f, "predicate")?)?,
            required_request: r.id(r.get(f, "required_request")?)?,
            required_decision: r.digest(r.get(f, "required_decision")?)?,
            waveform: WaveformId(r.digest(r.get(f, "waveform")?)?),
            frames: r.u32(r.get(f, "frames")?)?,
            transition_id: r.u32(r.get(f, "transition_id")?)?,
            credit_delta: r.i32(r.get(f, "credit_delta")?)?,
            next_default: r.unsigned(r.get(f, "next_default")?)?,
        }),
        "capsule" => {
            let c = r.get(f, "capsule")?;
            capsules.push((
                r.opportunity(r.get(f, "opportunity_id")?)?,
                r.u32(r.get(f, "path_id")?)?,
                Capsule {
                    capsule_id: r.unsigned(r.get(c, "capsule_id")?)?,
                    waveform: WaveformId(r.digest(r.get(c, "waveform")?)?),
                    frames: r.u32(r.get(c, "frames")?)?,
                    max_key_samples: r.u32(r.get(c, "max_key_samples")?)?,
                },
            ));
        }
        _ => return Ok(false),
    }
    Ok(true)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    S1a,
    S1b,
    Negative,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileEntry {
    pub name: String,
    pub digest: Digest,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataEntry {
    pub name: String,
    pub digest: Digest,
    pub bytes: u64,
    pub frames: u64,
    pub rate: u32,
    pub channels: u8,
    pub format: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Comparators {
    pub digest: Digest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub history_samples: u64,
    pub tone_history_samples: u64,
    pub hann_cache_blocks: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub schema_version: u32,
    pub kind: Kind,
    pub files: Vec<FileEntry>,
    pub data: Vec<DataEntry>,
    pub comparators: Comparators,
    pub session_id: u128,
    pub config_gen: u64,
    pub authority_gen: u64,
    pub grid_epoch: u32,
    pub limits: Limits,
    /// The last sample of the run, the latest deadline of any job (design §5.3 gate (e)).
    pub horizon_sample: i64,
    /// The data entry the capture source plays: the tape, or a stream derived
    /// from it (the IRS tape retuned onto our pair).
    pub capture: String,
    pub raw: Value,
}

fn name(s: &str) -> Result<()> {
    if s.is_empty()
        || s == "."
        || s.contains('/')
        || s.contains('\\')
        || s.contains("..")
        || s == "manifest.json"
        || s.contains('\0')
    {
        return Err(Read {
            file: "manifest.json",
        }
        .bad("plain file name"));
    }
    Ok(())
}

/// The facts the generator did not produce (design §4.1, §4.4): a fixture
/// missing any of them cannot be checked independently, so it is refused.
fn provenance(r: &Read, v: &Value) -> Result<()> {
    let strings =
        |v: &Value| -> Result<()> { r.array(v)?.iter().try_for_each(|s| r.string(s).map(drop)) };
    let object = |k: &str| -> Result<&Value> {
        let x = r.get(v, k)?;
        x.as_object().map(|_| x).ok_or_else(|| r.bad(k))
    };
    let reference = object("reference")?;
    r.string(r.get(reference, "source_revision")?)?;
    r.digest(r.get(reference, "normalized_ast_digest")?)?;
    r.string(r.get(reference, "rx_fingerprint")?)?;
    strings(r.get(reference, "argv")?)?;
    strings(r.get(reference, "forced_python_paths")?)?;
    let generator = object("generator")?;
    r.string(r.get(generator, "path")?)?;
    r.string(r.get(generator, "revision")?)?;
    r.digest(r.get(generator, "digest")?)?;
    if r.string(r.get(v, "arithmetic_id")?)?.is_empty() {
        return Err(r.bad("arithmetic_id"));
    }
    object("clock_profile")?;
    object("initial_state")?;
    for k in ["r5_join", "labels"] {
        let x = r.get(v, k)?;
        if !(x.is_object() || x.is_array()) {
            return Err(r.bad(k));
        }
    }
    r.boolean(r.get(v, "r5_exact")?)?;
    r.array(r.get(v, "unresolved")?)?;
    Ok(())
}

fn manifest(v: Value) -> Result<Manifest> {
    let r = Read {
        file: "manifest.json",
    };
    let schema_version = r.u32(r.get(&v, "schema_version")?)?;
    let kind = match r.string(r.get(&v, "kind")?)? {
        "s1a" => Kind::S1a,
        "s1b" => Kind::S1b,
        "negative" => Kind::Negative,
        _ => return Err(r.bad("kind")),
    };
    // Version 2 names the S1b additions; version 1 files keep their decoder.
    match (kind, schema_version) {
        (Kind::S1a, 1) | (Kind::S1b, 2) | (Kind::Negative, 1 | 2) => {}
        _ => return Err(r.bad("schema_version")),
    }
    let mut seen = BTreeSet::new();
    let mut files = Vec::new();
    for f in r.array(r.get(&v, "files")?)? {
        let n = r.string(r.get(f, "name")?)?;
        name(n)?;
        if !seen.insert(n.to_owned()) {
            return Err(r.bad("duplicate file name"));
        }
        files.push(FileEntry {
            name: n.into(),
            digest: r.digest(r.get(f, "digest")?)?,
            bytes: r.unsigned(r.get(f, "bytes")?)?,
        });
    }
    for required in [
        "script.jsonl",
        "events.jsonl",
        "witness.jsonl",
        "final.json",
    ] {
        if !seen.contains(required) {
            return Err(r.bad(required));
        }
    }
    for s1b_only in ["plans.jsonl", "ledger.jsonl"] {
        match (kind, seen.contains(s1b_only)) {
            (Kind::S1b, false) => return Err(r.bad(s1b_only)),
            (Kind::Negative, false) if schema_version == 2 => return Err(r.bad(s1b_only)),
            (Kind::S1a, true) => return Err(r.bad("S1b file in an S1a fixture")),
            _ => {}
        }
    }
    provenance(&r, &v)?;
    seen.clear();
    let mut data = Vec::new();
    for f in r.array(r.get(&v, "data")?)? {
        let n = r.string(r.get(f, "name")?)?;
        name(n)?;
        if !seen.insert(n.to_owned()) {
            return Err(r.bad("duplicate data name"));
        }
        data.push(DataEntry {
            name: n.into(),
            digest: r.digest(r.get(f, "digest")?)?,
            bytes: r.unsigned(r.get(f, "bytes")?)?,
            frames: r.unsigned(r.get(f, "frames")?)?,
            rate: r.u32(r.get(f, "rate")?)?,
            channels: r.u8(r.get(f, "channels")?)?,
            format: r.string(r.get(f, "format")?)?.into(),
        });
    }
    let l = r.get(&v, "limits")?;
    Ok(Manifest {
        schema_version,
        kind,
        files,
        data,
        comparators: Comparators {
            digest: r.digest(r.get(r.get(&v, "comparators")?, "digest")?)?,
        },
        session_id: r.session(r.get(&v, "session_id")?)?,
        config_gen: r.unsigned(r.get(&v, "config_gen")?)?,
        authority_gen: r.unsigned(r.get(&v, "authority_gen")?)?,
        grid_epoch: r.u32(r.get(&v, "grid_epoch")?)?,
        limits: Limits {
            history_samples: r.unsigned(r.get(l, "history_samples")?)?,
            tone_history_samples: r.unsigned(r.get(l, "tone_history_samples")?)?,
            hann_cache_blocks: r.unsigned(r.get(l, "hann_cache_blocks")?)?,
        },
        horizon_sample: r.signed(r.get(&v, "horizon_sample")?)?,
        capture: r.string(r.get(r.get(&v, "capture")?, "stream")?)?.into(),
        raw: v,
    })
}

#[derive(Debug)]
pub struct Fixture {
    pub id: Digest,
    pub manifest: Manifest,
    pub script: Vec<ScriptLine>,
    pub plans: Option<Plans>,
    /// The version-2 additions, checked against everything else.
    pub s1b: Option<s1b::S1b>,
    pub files: BTreeMap<String, Vec<u8>>,
}

fn check_digest(bytes: &[u8], digest: Digest, name: &str) -> Result<()> {
    if sha256(bytes) != digest {
        return Err(FixtureError::DigestMismatch { name: name.into() });
    }
    Ok(())
}

fn verified(path: &Path, n: &str, len: u64, digest: Digest) -> Result<Vec<u8>> {
    let bytes = fs::read(path)?;
    if bytes.len() as u64 != len {
        return Err(FixtureError::LengthMismatch { name: n.into() });
    }
    check_digest(&bytes, digest, n)?;
    Ok(bytes)
}

fn check_canonical(bytes: &[u8], name: &str) -> Result<()> {
    if name.ends_with(".jsonl") {
        lines(bytes, name)?;
    } else if name.ends_with(".json") {
        parse(bytes, name)?;
    }
    Ok(())
}

/// `i16` is a 48 kHz PCM16 WAV tape; `f32` is mono little-endian PCM named
/// `<waveform>.f32`, whose waveform ID is its file digest.
fn check_data(d: &DataEntry, bytes: &[u8]) -> Result<()> {
    let (frames, channels) = match d.format.as_str() {
        "i16" => capture::read_wav(bytes)
            .map(|(pcm, ch)| (pcm.len() as u64, ch))
            .map_err(|_| FixtureError::DataMismatch {
                name: d.name.clone(),
            })?,
        "f32"
            if bytes.len() % 4 == 0
                && d.name == format!("{}.f32", to_hex(&d.digest))
                && bytes
                    .chunks_exact(4)
                    .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()) =>
        {
            (bytes.len() as u64 / 4, 1)
        }
        _ => {
            return Err(FixtureError::DataMismatch {
                name: d.name.clone(),
            });
        }
    };
    if (d.frames, d.channels, d.rate) != (frames, channels, 48_000) {
        return Err(FixtureError::DataMismatch {
            name: d.name.clone(),
        });
    }
    Ok(())
}

/// A clean fixture's request is due after it is released; a cutoff at or before
/// its release is the late-release case, which only a negative fixture carries.
fn check_cutoffs(script: &[ScriptLine]) -> Result<()> {
    for l in script {
        if let Op::Request(r) = &l.op {
            if r.cutoff_sample <= r.release_sample {
                return Err(FixtureError::Malformed {
                    file: "script.jsonl".into(),
                    what: format!("cutoff at or before release (seq {})", l.seq),
                });
            }
        }
    }
    Ok(())
}

pub fn open(dir: &Path, data_root: &Path) -> Result<Fixture> {
    let bytes = fs::read(dir.join("manifest.json"))?;
    let v = parse(&bytes, "manifest.json")?;
    let id = sha256(&bytes);
    if dir.file_name().and_then(|s| s.to_str()) != Some(to_hex(&id).as_str()) {
        return Err(FixtureError::IdMismatch);
    }
    let manifest = manifest(v)?;
    let comparators = fs::read(
        dir.parent()
            .ok_or_else(|| {
                Read {
                    file: "manifest.json",
                }
                .bad("fixture parent")
            })?
            .join("comparators.json"),
    )?;
    check_digest(
        &comparators,
        manifest.comparators.digest,
        "comparators.json",
    )?;
    parse(&comparators, "comparators.json")?;
    let mut files = BTreeMap::new();
    for f in &manifest.files {
        let bytes = verified(&dir.join(&f.name), &f.name, f.bytes, f.digest)?;
        check_canonical(&bytes, &f.name)?;
        files.insert(f.name.clone(), bytes);
    }
    for entry in fs::read_dir(dir)? {
        let n = entry?.file_name().to_string_lossy().into_owned();
        if n != "manifest.json" && !files.contains_key(&n) {
            return Err(FixtureError::Unlisted(n));
        }
    }
    for d in &manifest.data {
        let bytes = verified(&data_root.join(&d.name), &d.name, d.bytes, d.digest)?;
        check_data(d, &bytes)?;
    }
    if !manifest.data.iter().any(|d| d.name == manifest.capture) {
        return Err(Read {
            file: "manifest.json",
        }
        .bad("capture names no data entry"));
    }
    let script = decode_script(&files["script.jsonl"])?;
    if manifest.kind != Kind::Negative {
        check_cutoffs(&script)?;
    }
    if let Some(l) = script
        .iter()
        .find(|l| l.at_sample > manifest.horizon_sample)
    {
        return Err(FixtureError::Malformed {
            file: "script.jsonl".into(),
            what: format!("line past horizon_sample (seq {})", l.seq),
        });
    }
    let r = Read {
        file: "events.jsonl",
    };
    for (i, v) in lines(&files["events.jsonl"], r.file)?.iter().enumerate() {
        if r.signed(r.get(v, "at_sample")?)? > manifest.horizon_sample {
            return Err(FixtureError::Malformed {
                file: r.file.into(),
                what: format!("event past horizon_sample (line {i})"),
            });
        }
    }
    let (plans, s1b) = if manifest.schema_version == 2 {
        let (plans, s1b) = s1b::check(
            &manifest,
            &script,
            &files,
            s1b::decode_plans(&files["plans.jsonl"])?,
        )?;
        (Some(plans), Some(s1b))
    } else {
        let plans = files
            .get("plans.jsonl")
            .map(|b| decode_plans(b))
            .transpose()?;
        (plans, None)
    };
    let mut fixture = Fixture {
        id,
        manifest,
        script,
        plans,
        s1b,
        files,
    };
    // A fault case is checked against its clean fixture, which lives beside it.
    if fixture.manifest.kind == Kind::S1b
        && let Some(script) = fixture.s1b.as_ref().and_then(|s| s.fault_script.as_ref())
    {
        let clean = open(
            &dir.with_file_name(to_hex(&script.clean_fixture_id)),
            data_root,
        )?;
        let classified = faults::against_clean(&fixture, &clean)?;
        fixture.s1b.as_mut().unwrap().classification = Some(classified);
    }
    Ok(fixture)
}

pub fn write(
    root: &Path,
    mut manifest_body: Value,
    files: &[(&str, Vec<u8>)],
) -> Result<(PathBuf, Digest)> {
    let r = Read {
        file: "manifest.json",
    };
    let mut ordered = BTreeMap::new();
    for (n, b) in files {
        name(n)?;
        if ordered.insert(*n, b).is_some() {
            return Err(r.bad("duplicate file name"));
        }
        check_canonical(b, n)?;
        if *n == "script.jsonl" {
            for v in lines(b, n)? {
                Read { file: n }.script(&v)?;
            }
        }
        if *n == "plans.jsonl" {
            if manifest_body.get("schema_version") == Some(&json!(2)) {
                s1b::decode_plans(b)?;
            } else {
                decode_plans(b)?;
            }
        }
    }
    let entries = ordered
        .iter()
        .map(|(n, b)| json!({"name":n,"bytes":b.len(),"digest":to_hex(&sha256(b))}))
        .collect::<Vec<_>>();
    manifest_body
        .as_object_mut()
        .ok_or_else(|| r.bad("manifest object"))?
        .insert("files".into(), json!(entries));
    let bytes = canonical(&manifest_body)?.into_bytes();
    manifest(manifest_body)?;
    let id = sha256(&bytes);
    let dir = root.join(to_hex(&id));
    if dir.exists() {
        for entry in fs::read_dir(&dir)? {
            let n = entry?.file_name().to_string_lossy().into_owned();
            if n != "manifest.json" && !ordered.contains_key(n.as_str()) {
                return Err(FixtureError::Unlisted(n));
            }
        }
    }
    fs::create_dir_all(&dir)?;
    for (n, b) in ordered {
        fs::write(dir.join(n), b)?;
    }
    fs::write(dir.join("manifest.json"), bytes)?;
    Ok((dir, id))
}
