// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The build identity an S1a receipt records (S1 design §5.4).
use std::{collections::BTreeSet, env, fs, path::Path, process::Command};

#[path = "src/source_identity.rs"]
mod source_identity;

/// `key` in this crate's `[profile.<name>]`, overridden as cargo overrides it,
/// by `CARGO_PROFILE_<NAME>_<KEY>`; cargo gives build scripts neither.
fn profile_setting(name: &str, key: &str) -> String {
    let var = format!(
        "CARGO_PROFILE_{}_{}",
        name.to_uppercase(),
        key.to_uppercase().replace('-', "_")
    );
    println!("cargo:rerun-if-env-changed={var}");
    if let Ok(v) = env::var(&var) {
        return v;
    }
    let manifest = fs::read_to_string("Cargo.toml").unwrap_or_default();
    let header = format!("[profile.{name}]");
    manifest
        .lines()
        .skip_while(|l| l.trim() != header)
        .skip(1)
        .take_while(|l| !l.trim_start().starts_with('['))
        .find_map(|l| {
            let (k, v) = l.split_once('=')?;
            (k.trim() == key).then(|| v.trim().trim_matches('"').to_owned())
        })
        .unwrap_or_else(|| "default".into())
}

fn main() {
    let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let version = Command::new(rustc)
        .arg("-vV")
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .next()
                .unwrap_or("")
                .to_owned()
        })
        .unwrap_or_default();
    let flags = env::var("CARGO_ENCODED_RUSTFLAGS")
        .unwrap_or_default()
        .replace('\x1f', " ");
    let profile = env::var("PROFILE").unwrap_or_default();
    let section = if profile == "release" {
        "release"
    } else {
        "dev"
    };
    for (key, value) in [
        ("S1_RUSTC", version),
        ("S1_TARGET", env::var("TARGET").unwrap_or_default()),
        ("S1_OPT_LEVEL", env::var("OPT_LEVEL").unwrap_or_default()),
        ("S1_LTO", profile_setting(section, "lto")),
        (
            "S1_CODEGEN_UNITS",
            profile_setting(section, "codegen-units"),
        ),
        ("S1_PROFILE", profile),
        ("S1_RUSTFLAGS", flags),
    ] {
        println!("cargo:rustc-env={key}={value}");
    }
    // The native tree is everything this binary compiles: the engine, this
    // crate and their locks. An empty identity is no identity.
    let manifest = env::var("CARGO_MANIFEST_DIR").unwrap();
    let native = Path::new(&manifest).join("..");
    let out = env::var("OUT_DIR").unwrap();
    let source = source_identity::of(&native, Path::new(&out));
    let (revision, dirty, identity) = source
        .as_ref()
        .map_or((String::new(), String::new(), String::new()), |s| {
            (s.revision.clone(), s.dirty.to_string(), s.identity.clone())
        });
    println!("cargo:rustc-env=S1_SOURCE_REVISION={revision}");
    println!("cargo:rustc-env=S1_SOURCE_DIRTY={dirty}");
    println!("cargo:rustc-env=S1_SOURCE_IDENTITY={identity}");
    for input in source.iter().flat_map(|s| &s.inputs) {
        // A missing path would rerun the script on every build.
        if input.exists() {
            println!("cargo:rerun-if-changed={}", input.display());
        }
    }
    if let Some(source) = source.as_ref().filter(|s| s.revision == "unversioned") {
        // Files alone cannot notify cargo of an added or removed tree entry.
        let mut directories = BTreeSet::from([native.clone()]);
        for input in &source.inputs {
            directories.extend(
                input
                    .ancestors()
                    .skip(1)
                    .take_while(|p| p.starts_with(&native))
                    .map(Path::to_path_buf),
            );
        }
        for directory in directories {
            println!("cargo:rerun-if-changed={}", directory.display());
        }
    }
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
}
