// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::{collections::BTreeSet, fmt, fs, path::Path};

use serde_json::{Value, json};

use crate::fixture;

pub const FLOAT_PATHS: [&str; 12] = [
    "Profile.p1",
    "Profile.wide",
    "Profile.centres",
    "Grid.position_s",
    "Grid.excess",
    "Acquire.offset_s",
    "Timing",
    "Observation.t_s",
    "Connect.offset_hz",
    "Reply.ms",
    "Reply.concurrency",
    "Reply.weaker_db",
];
pub const EPS: f64 = f64::EPSILON;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompareError {
    Value(String),
    Malformed(String),
    Io(String),
}

impl CompareError {
    pub fn to_json(&self) -> Value {
        let kind = match self {
            Self::Value(_) => "value",
            Self::Malformed(_) => "malformed",
            Self::Io(_) => "io",
        };
        json!({"kind": kind, "message": self.to_string()})
    }
}

impl fmt::Display for CompareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value(s) | Self::Malformed(s) | Self::Io(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for CompareError {}
impl From<std::io::Error> for CompareError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

type Result<T> = std::result::Result<T, CompareError>;

fn invalid(s: &str) -> CompareError {
    CompareError::Value(s.into())
}
fn malformed(s: &str) -> CompareError {
    CompareError::Malformed(s.into())
}
fn get<'a>(v: &'a Value, key: &str) -> Result<&'a Value> {
    v.as_object()
        .and_then(|o| o.get(key))
        .ok_or_else(|| malformed(key))
}
fn object(v: &Value) -> Result<&serde_json::Map<String, Value>> {
    v.as_object().ok_or_else(|| malformed("expected dict"))
}
fn list(v: &Value) -> Result<&Vec<Value>> {
    v.as_array().ok_or_else(|| malformed("expected list"))
}
fn keys(v: &Value) -> Result<BTreeSet<&str>> {
    Ok(object(v)?.keys().map(String::as_str).collect())
}

pub fn py_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Bool(x), Value::Number(y)) | (Value::Number(y), Value::Bool(x)) => {
            y.as_f64() == Some(if *x { 1.0 } else { 0.0 })
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| py_eq(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && a.iter().all(|(k, a)| b.get(k).is_some_and(|b| py_eq(a, b)))
        }
        (Value::Number(a), Value::Number(b)) => {
            if a.is_f64() || b.is_f64() {
                a.as_f64() == b.as_f64()
            } else {
                a == b
            }
        }
        _ => a == b,
    }
}

fn py_type(v: &Value) -> u8 {
    match v {
        Value::Null => 0,
        Value::Bool(_) => 1,
        Value::Number(n) if n.is_f64() => 2,
        Value::Number(_) => 3,
        Value::String(_) => 4,
        Value::Array(_) => 5,
        Value::Object(_) => 6,
    }
}

fn is_hex(s: &str) -> bool {
    s.len() == 16
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::String(s) => {
            let quote = if s.contains('\'') && !s.contains('"') {
                '"'
            } else {
                '\''
            };
            let mut out = String::new();
            out.push(quote);
            for c in s.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => {
                        out.push('\\');
                        out.push(c);
                    }
                    c if c.is_control() && (c as u32) <= 255 => {
                        out.push_str(&format!("\\x{:02x}", c as u32));
                    }
                    c => out.push(c),
                }
            }
            out.push(quote);
            out
        }
        Value::Array(a) => format!("[{}]", a.iter().map(repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| { format!("{}: {}", repr(&json!(k)), repr(v)) })
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Number(n) => n.to_string(),
    }
}

pub fn number(v: &Value) -> Result<f64> {
    let s = v
        .as_str()
        .filter(|s| is_hex(s))
        .ok_or_else(|| invalid(&format!("invalid f64 bits: {}", repr(v))))?;
    Ok(f64::from_bits(
        u64::from_str_radix(s, 16).map_err(|_| invalid("invalid f64 bits"))?,
    ))
}

pub fn decode(raw: &[u8]) -> Result<Value> {
    let mut quoted = false;
    let mut escaped = false;
    let mut start = None;
    for (i, &b) in raw.iter().chain(std::iter::once(&b' ')).enumerate() {
        if quoted {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                quoted = false;
            }
            continue;
        }
        if b == b'"' {
            quoted = true;
        }
        if b.is_ascii_whitespace() || b"{}[],:\"".contains(&b) {
            if let Some(s) = start.take() {
                let token = &raw[s..i];
                if [b"NaN".as_slice(), b"Infinity", b"-Infinity"].contains(&token)
                    || (token
                        .first()
                        .is_some_and(|c| c.is_ascii_digit() || *c == b'-')
                        && token.iter().any(|c| b".eE".contains(c)))
                {
                    return Err(invalid(&format!(
                        "JSON float forbidden: {}",
                        String::from_utf8_lossy(token)
                    )));
                }
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    let v: Value = serde_json::from_slice(raw).map_err(|e| invalid(&e.to_string()))?;
    let canonical = fixture::canonical(&v).map_err(|_| invalid("JSON float forbidden"))?;
    if canonical.as_bytes() != raw {
        return Err(invalid("non-canonical JSON"));
    }
    Ok(v)
}

pub fn read_lines(path: impl AsRef<Path>) -> Result<Vec<Value>> {
    let path = path.as_ref();
    let raw = fs::read(path)?;
    if !raw.is_empty() && !raw.ends_with(b"\n") {
        return Err(invalid(&format!(
            "{}: missing final newline",
            path.display()
        )));
    }
    // Python bytes.splitlines also recognises carriage returns and CRLF.
    let mut lines = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'\r' || raw[i] == b'\n' {
            lines.push(decode(&raw[start..i])?);
            if raw[i] == b'\r' && raw.get(i + 1) == Some(&b'\n') {
                i += 1;
            }
            start = i + 1;
        }
        i += 1;
    }
    Ok(lines)
}

fn check_paths(registry: &Value) -> Result<()> {
    let paths = get(registry, "paths")?;
    if !paths.is_object() || keys(paths)? != FLOAT_PATHS.into_iter().collect() {
        return Err(invalid("registry float paths differ"));
    }
    Ok(())
}

pub fn load_registry(path: impl AsRef<Path>) -> Result<Value> {
    let registry = decode(&fs::read(path)?)?;
    let version = object(&registry)?
        .get("schema_version")
        .unwrap_or(&Value::Null);
    if version.as_u64() != Some(1) || py_type(version) != 3 {
        return Err(invalid("unsupported registry schema"));
    }
    if !registry.get("paths").is_some_and(Value::is_object) {
        return Err(invalid("registry float paths differ"));
    }
    check_paths(&registry)?;
    for (path, entry) in object(&registry["paths"])? {
        let c = get(entry, "comparator")?;
        if !c.is_object() || object(c)?.len() != 1 {
            return Err(invalid("invalid comparator"));
        }
        let (kind, params) = comparator(c)?;
        let expected = match path.as_str() {
            "Profile.p1" | "Profile.wide" => "hann_bin_bound",
            "Grid.excess" | "Timing" | "Acquire.offset_s" => "abs",
            "Reply.weaker_db" => "abs_and_rendering",
            _ => "exact",
        };
        if kind != expected {
            return Err(invalid(&format!("invalid comparator for {path}")));
        }
        if !params.is_object() {
            return Err(invalid("invalid comparator parameters"));
        }
        let valid = match kind {
            "exact" => object(params)?.is_empty(),
            "hann_bin_bound" => {
                py_eq(params, &json!({"bin_eps": 128, "lipschitz_eps": 16}))
                    && object(params)?.values().all(|v| py_type(v) == 3)
            }
            "abs" | "abs_and_rendering" => {
                let expected: BTreeSet<_> = if kind == "abs" {
                    ["bound"].into_iter().collect()
                } else {
                    ["bound", "decimals"].into_iter().collect()
                };
                let bound = number(params.get("bound").unwrap_or(&Value::Null))?;
                keys(params)? == expected
                    && bound.is_finite()
                    && bound >= 0.0
                    && (kind == "abs"
                        || (py_type(&params["decimals"]) == 3
                            && params["decimals"].as_u64() == Some(1)))
            }
            _ => false,
        };
        if !valid {
            return Err(invalid("invalid comparator parameters"));
        }
    }
    Ok(registry)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Location {
    Key(String),
    Index(usize),
}

pub fn float_path(location: &[Location], value: &Value) -> Result<Option<&'static str>> {
    let stripped: Vec<_> = location
        .iter()
        .filter_map(|k| match k {
            Location::Key(k) => Some(k.as_str()),
            Location::Index(_) => None,
        })
        .collect();
    let path = match stripped.as_slice() {
        ["profile", "p1"] => Some("Profile.p1"),
        ["profile", "wide"] => Some("Profile.wide"),
        ["profile", "centres"] => Some("Profile.centres"),
        ["grid", "result", "position_s"] => Some("Grid.position_s"),
        ["grid", "result", "excess"] => Some("Grid.excess"),
        ["acquire", "result", "offset_s"] => Some("Acquire.offset_s"),
        ["timing", "value"] => Some("Timing"),
        ["rolling", "observations", "t_s"] => Some("Observation.t_s"),
        ["rolling", "observations", "connect", "offset_hz"] => Some("Connect.offset_hz"),
        ["rolling", "observations", "reply", "ms"] => Some("Reply.ms"),
        ["rolling", "observations", "reply", "concurrency"] => Some("Reply.concurrency"),
        ["rolling", "observations", "reply", "weaker_db"] => Some("Reply.weaker_db"),
        _ => None,
    };
    let excluded = stripped
        .last()
        .is_some_and(|k| ["payload", "callsign", "variant", "source", "kind"].contains(k));
    if path.is_none()
        && (value.as_number().is_some_and(|n| n.is_f64())
            || (!excluded && value.as_str().is_some_and(is_hex)))
    {
        let items = stripped
            .iter()
            .map(|k| repr(&json!(k)))
            .collect::<Vec<_>>()
            .join(", ");
        let suffix = if stripped.len() == 1 { "," } else { "" };
        return Err(invalid(&format!("unmapped float path: ({items}{suffix})")));
    }
    Ok(path)
}

fn comparator(c: &Value) -> Result<(&str, &Value)> {
    object(c)?
        .iter()
        .next()
        .map(|(k, v)| (k.as_str(), v))
        .ok_or_else(|| malformed("empty comparator"))
}

pub fn float_bound(
    reference: f64,
    c: &Value,
    witness: Option<&Value>,
    index: Option<usize>,
) -> Result<f64> {
    let (kind, params) = comparator(c)?;
    if kind == "hann_bin_bound" {
        let w = witness.ok_or_else(|| malformed("missing profile witness"))?;
        let i = index.ok_or_else(|| malformed("missing profile index"))?;
        let operand = |name| -> Result<f64> {
            number(
                list(get(w, name)?)?
                    .get(i)
                    .ok_or_else(|| malformed("profile index"))?,
            )
        };
        let floor = operand("floor")?;
        let l1 = operand("l1")?;
        let scalar = |name| -> Result<f64> {
            get(params, name)?
                .as_f64()
                .ok_or_else(|| malformed("numeric parameter"))
        };
        let error = scalar("bin_eps")? * EPS * l1;
        if !(floor.is_finite() && l1.is_finite() && l1 >= 0.0 && floor > error) {
            return Err(invalid("invalid profile witness: floor must exceed error"));
        }
        Ok(error * (1.0 + reference.abs()) / (floor - error)
            + scalar("lipschitz_eps")? * EPS * reference.abs())
    } else {
        params.get("bound").map(number).unwrap_or(Ok(0.0))
    }
}

fn validate(v: &Value, location: &mut Vec<Location>) -> Result<()> {
    if float_path(location, v)?.is_some() && !v.is_null() && !v.is_array() {
        number(v)?;
    }
    match v {
        Value::Object(o) => {
            for (k, child) in o {
                location.push(Location::Key(k.clone()));
                validate(child, location)?;
                location.pop();
            }
        }
        Value::Array(a) => {
            for (i, child) in a.iter().enumerate() {
                location.push(Location::Index(i));
                validate(child, location)?;
                location.pop();
            }
        }
        _ => {}
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mismatch {
    pub seq: Value,
    pub request_id: Value,
    pub path: String,
    pub reason: String,
}

impl Mismatch {
    pub fn to_json(&self) -> Value {
        json!({"seq": self.seq, "request_id": self.request_id,
            "path": self.path, "reason": self.reason})
    }
}

struct Walk<'a> {
    registry: &'a Value,
    witness: Option<&'a Value>,
    seq: Value,
    request_id: Value,
    mismatches: &'a mut Vec<Mismatch>,
}

impl Walk<'_> {
    fn fail(&mut self, path: &str, reason: &str) {
        self.mismatches.push(Mismatch {
            seq: self.seq.clone(),
            request_id: self.request_id.clone(),
            path: path.into(),
            reason: reason.into(),
        });
    }

    fn walk(&mut self, r: &Value, g: &Value, loc: &mut Vec<Location>, label: &str) -> Result<()> {
        let path = float_path(loc, r)?;
        if path != float_path(loc, g)? {
            return Err(invalid("float path differs"));
        }
        if let Some(path) = path.filter(|_| !r.is_array() && !g.is_array()) {
            if r.is_null() || g.is_null() {
                if !py_eq(r, g) {
                    self.fail(label, "optional float differs");
                }
                return Ok(());
            }
            let (x, y) = (number(r)?, number(g)?);
            let c = get(get(get(self.registry, "paths")?, path)?, "comparator")?;
            let index = match loc.last() {
                Some(Location::Index(i)) => Some(*i),
                _ => None,
            };
            let bound = float_bound(x, c, self.witness, index)?;
            let (kind, params) = comparator(c)?;
            let ok = if !x.is_finite() || !y.is_finite() || kind == "exact" {
                py_eq(r, g)
            } else {
                let mut ok = (x - y).abs() <= bound;
                if kind == "abs_and_rendering" {
                    let d = get(params, "decimals")?
                        .as_u64()
                        .ok_or_else(|| malformed("rendering decimals"))?
                        as usize;
                    ok &= format!("{x:.*}", d) == format!("{y:.*}", d);
                }
                ok
            };
            if !ok {
                self.fail(label, &format!("{path} comparator failed"));
            }
        } else if r.is_object() && g.is_object() {
            let (rk, gk) = (keys(r)?, keys(g)?);
            if rk != gk {
                self.fail(label, "fields differ");
            }
            for k in rk.union(&gk) {
                loc.push(Location::Key((*k).into()));
                self.walk(
                    r.get(*k).unwrap_or(&Value::Null),
                    g.get(*k).unwrap_or(&Value::Null),
                    loc,
                    &format!("{label}.{k}"),
                )?;
                loc.pop();
            }
        } else if let (Some(r), Some(g)) = (r.as_array(), g.as_array()) {
            if r.len() != g.len() {
                self.fail(label, "array length differs");
            }
            for (i, (r, g)) in r.iter().zip(g).enumerate() {
                loc.push(Location::Index(i));
                self.walk(r, g, loc, &format!("{label}[{i}]"))?;
                loc.pop();
            }
        } else if py_type(r) != py_type(g) || !py_eq(r, g) {
            self.fail(label, "exact field differs");
        }
        Ok(())
    }
}

pub fn compare(
    expected: &[Value],
    actual: &[Value],
    expected_witnesses: &[Value],
    registry: &Value,
) -> Result<Vec<Mismatch>> {
    check_paths(registry)?;
    let mut profiles = Vec::new();
    for e in expected {
        let ev = get(e, "event")?;
        object(ev)?;
        if let Some(v) = ev.get("verdict") {
            object(v)?;
            if v.get("kind").is_some_and(|k| py_eq(k, &json!("profile"))) {
                profiles.push(v);
            }
        }
    }
    if profiles.len() != expected_witnesses.len() {
        return Err(invalid("profile witness count differs"));
    }
    let mut witnesses: Vec<(&Value, &Value)> = Vec::new();
    for (v, w) in profiles.into_iter().zip(expected_witnesses) {
        let id = get(v, "id")?;
        if !py_eq(id, get(w, "id")?) {
            return Err(invalid("profile witness id differs"));
        }
        object(id)?;
        let p = get(get(v, "outputs")?, "profile")?;
        let operands = get(w, "profile")?;
        let mut lengths = Vec::new();
        for k in ["p1", "wide", "centres"] {
            lengths.push(list(get(p, k)?)?.len());
        }
        for k in ["floor", "l1"] {
            lengths.push(list(get(operands, k)?)?.len());
        }
        if lengths.iter().any(|n| *n != lengths[0]) {
            return Err(invalid("profile witness lengths differ"));
        }
        for i in 0..lengths[0] {
            float_bound(
                0.0,
                &registry["paths"]["Profile.p1"]["comparator"],
                Some(operands),
                Some(i),
            )?;
        }
        if let Some((_, old)) = witnesses.iter_mut().find(|(old_id, _)| py_eq(old_id, id)) {
            *old = operands;
        } else {
            witnesses.push((id, operands));
        }
    }
    for e in expected.iter().chain(actual) {
        let ev = get(e, "event")?;
        object(ev)?;
        if let Some(v) = ev.get("verdict") {
            validate(get(v, "outputs")?, &mut Vec::new())?;
        }
    }
    let mut mismatches = Vec::new();
    for i in 0..expected.len().max(actual.len()) {
        let (e, a) = (expected.get(i), actual.get(i));
        let event = e.or(a).ok_or_else(|| malformed("missing event"))?;
        let body = get(event, "event")?;
        let empty = json!({});
        let v = body.get("verdict").unwrap_or(&empty);
        object(v)?;
        // Python evaluates the default argument to dict.get eagerly.
        let disposition = body.get("disposition").unwrap_or(&empty);
        object(disposition)?;
        let request_id = v
            .get("id")
            .or_else(|| disposition.get("id"))
            .cloned()
            .unwrap_or(Value::Null);
        let seq = get(event, "seq")?.clone();
        let mut walk = Walk {
            registry,
            witness: None,
            seq,
            request_id,
            mismatches: &mut mismatches,
        };
        let (Some(e), Some(a)) = (e, a) else {
            walk.fail(
                "event",
                if e.is_none() {
                    "extra event"
                } else {
                    "missing event"
                },
            );
            continue;
        };
        let (eb, ab) = (get(e, "event")?, get(a, "event")?);
        object(ab)?;
        if eb.get("verdict").is_none() || ab.get("verdict").is_none() {
            if !py_eq(e, a) {
                walk.fail("event", "non-verdict event differs");
            }
            continue;
        }
        let id = get(v, "id")?;
        object(id)?;
        walk.witness = witnesses
            .iter()
            .find(|(wid, _)| py_eq(wid, id))
            .map(|(_, w)| *w);
        let (ev, av) = (get(eb, "verdict")?, get(ab, "verdict")?);
        for k in keys(e)?.union(&keys(a)?) {
            if *k != "event"
                && !py_eq(
                    e.get(*k).unwrap_or(&Value::Null),
                    a.get(*k).unwrap_or(&Value::Null),
                )
            {
                walk.fail(k, "event field differs");
            }
        }
        for k in keys(ev)?.union(&keys(av)?) {
            if *k == "outputs" {
                walk.walk(
                    ev.get(*k).unwrap_or(&Value::Null),
                    av.get(*k).unwrap_or(&Value::Null),
                    &mut Vec::new(),
                    "outputs",
                )?;
            } else if *k != "bits_digest"
                && (ev.get(*k).is_none() || av.get(*k).is_none() || !py_eq(&ev[*k], &av[*k]))
            {
                walk.fail(k, "exact verdict field differs");
            }
        }
        if keys(eb)? != keys(ab)? {
            walk.fail("event", "event tags differ");
        }
    }
    Ok(mismatches)
}
