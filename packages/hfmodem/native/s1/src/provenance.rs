// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The build and host a receipt records (S1 design §5.4), and the identities
//! a bootstrap's bounds are bound to (S1b design §3.2).
use std::{env, fs, path::Path, sync::OnceLock};

use hfmodem_engine::boundary::Digest;
use serde_json::{Value, json};

use crate::{
    digest::{sha256, to_hex},
    harness, meter,
};

/// The six numerical thread caps, each of which must be 1.
pub fn caps() -> Result<Value, String> {
    let caps: serde_json::Map<String, Value> = harness::CAPS
        .iter()
        .map(|k| (k.to_string(), env::var(k).map_or(Value::Null, Value::from)))
        .collect();
    let unset: Vec<&str> = harness::CAPS
        .iter()
        .copied()
        .filter(|k| env::var(k).as_deref() != Ok("1"))
        .collect();
    if !unset.is_empty() {
        return Err(format!("thread caps must be 1: {}", unset.join(", ")));
    }
    Ok(caps.into())
}

pub fn build() -> Value {
    let lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
    let exe = env::current_exe().ok().and_then(|p| fs::read(p).ok());
    json!({
        "arithmetic_id": "p1-f32-scalar-h64-stream-v1",
        "target": env!("S1_TARGET"),
        "rustc": env!("S1_RUSTC"),
        "profile": env!("S1_PROFILE"),
        "opt_level": env!("S1_OPT_LEVEL"),
        "lto": env!("S1_LTO"),
        "codegen_units": env!("S1_CODEGEN_UNITS"),
        "rustflags": env!("S1_RUSTFLAGS"),
        "lock_sha256": fs::read(lock).ok().map(|b| to_hex(&sha256(&b))),
        "binary_sha256": exe.map(|b| to_hex(&sha256(&b))),
        "git_revision": source(env!("S1_SOURCE_REVISION")),
        "git_dirty": source(env!("S1_SOURCE_DIRTY")).map(|d| d == "true"),
        "source_identity": source(env!("S1_SOURCE_IDENTITY")),
    })
}

/// What the build script found, `None` where it found nothing.
fn source(s: &'static str) -> Option<&'static str> {
    (!s.is_empty()).then_some(s)
}

/// The build a bound measured, from what the build script saw: the native
/// tree's source identity with the compiler, target and profile. Not the
/// binary's hash, since the bootstrap and the paced runner are different
/// binaries of one build. `None` when the source had no identity: such a
/// build's bounds bind to nothing.
pub fn build_id() -> Option<Digest> {
    let identity = source(env!("S1_SOURCE_IDENTITY"))?;
    let mut b = build();
    let b = b.as_object_mut().unwrap();
    for k in ["binary_sha256", "git_revision", "git_dirty", "lock_sha256"] {
        b.remove(k);
    }
    b.insert("source_identity".into(), json!(identity));
    Some(sha256(serde_json::to_string(b).unwrap().as_bytes()))
}

pub fn platform(caps: Value, threads_start: Option<u32>, threads_end: Option<u32>) -> Value {
    let cpu = meter::cpu();
    json!({
        "os": env::consts::OS,
        "machine": meter::machine(),
        "cpu_model": cpu.model,
        "online_cpus": meter::online_cpus(),
        "frequency_khz": cpu.frequency_khz,
        "governor": cpu.governor,
        "affinity": cpu.affinity,
        "load": meter::load(),
        "nice": meter::nice(),
        "caps": caps,
        "threads": {"start": threads_start, "end": threads_end},
    })
}

/// OS, machine and CPU model: what makes one host's timings another's.
pub fn platform_id() -> String {
    let model = meter::cpu().model.unwrap_or_else(|| "unknown cpu".into());
    format!("{}/{}/{model}", env::consts::OS, meter::machine())
}

/// The machine, hashed so a receipt carries no hardware serial: its
/// IOPlatformUUID on macOS, its /etc/machine-id on Linux. Not the nodename,
/// which macOS renames with the network. `None` where neither is readable,
/// and a host without an identity binds no bounds.
pub fn host_id() -> Option<String> {
    static ID: OnceLock<Option<String>> = OnceLock::new();
    ID.get_or_init(|| {
        let m = machine_identity()?;
        Some(to_hex(&sha256(format!("hfmodem-s1b-host:{m}").as_bytes())))
    })
    .clone()
}

#[cfg(target_os = "macos")]
fn machine_identity() -> Option<String> {
    let out = std::process::Command::new("/usr/sbin/ioreg")
        .args(["-rd1", "-c", "IOPlatformExpertDevice"])
        .output()
        .ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    // `  "IOPlatformUUID" = "<uuid>"`
    let line = text.lines().find(|l| l.contains("\"IOPlatformUUID\""))?;
    let uuid = line.rsplit('"').nth(1)?;
    (!uuid.is_empty()).then(|| uuid.to_owned())
}

#[cfg(target_os = "linux")]
fn machine_identity() -> Option<String> {
    let id = fs::read_to_string("/etc/machine-id").ok()?;
    let id = id.trim();
    (!id.is_empty()).then(|| id.to_owned())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn machine_identity() -> Option<String> {
    None
}
