// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! What the harness's source may name (S1b design §3.1): OS calls only at
//! the reviewed platform boundary, threads only from the coordinator, and
//! the build profile of the bootstrap and the shipped workspace.
use std::{fs, path::Path};

fn tokens(src: &str) -> Vec<String> {
    src.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .collect()
}

fn rust_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

fn sources() -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    rust_files(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    files
}

#[test]
fn unsafe_code_and_libc_live_only_in_the_platform_boundary() {
    let platform = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/platform.rs");
    for f in sources() {
        let t = tokens(&fs::read_to_string(&f).unwrap());
        let named = t.iter().any(|t| t == "unsafe" || t == "libc" || t == "asm");
        assert_eq!(named, f == platform, "{}", f.display());
    }
}

#[test]
fn only_the_coordinator_starts_threads() {
    let runner = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/runner.rs");
    for f in sources() {
        let t = tokens(&fs::read_to_string(&f).unwrap());
        let spawns = t
            .windows(2)
            .any(|w| w[0] == "thread" && (w[1] == "spawn" || w[1] == "Builder" || w[1] == "scope"));
        assert_eq!(spawns, f == runner, "{}", f.display());
    }
}

/// A manifest's `[header]` section as sorted `key = value` settings.
fn section(manifest: &str, header: &str) -> Vec<String> {
    let text = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(manifest)).unwrap();
    let mut out: Vec<String> = text
        .lines()
        .skip_while(|l| l.trim() != header)
        .skip(1)
        .take_while(|l| !l.trim_start().starts_with('['))
        .filter_map(|l| {
            let (k, v) = l.split_once('#').map_or(l, |(l, _)| l).split_once('=')?;
            Some(format!("{} = {}", k.trim(), v.trim()))
        })
        .collect();
    out.sort();
    out
}

/// S1's build script reads its own manifest's profile into the build
/// identity, so the bootstrap and this runner are one build only while the
/// three profiles agree.
#[test]
fn the_runner_builds_as_the_bootstrap_and_the_shipped_workspace() {
    for header in ["[profile.release]", "[profile.dev.package.hfmodem-engine]"] {
        let here = section("Cargo.toml", header);
        assert!(!here.is_empty(), "{header}");
        assert_eq!(here, section("../Cargo.toml", header), "{header}");
        assert_eq!(here, section("../s1/Cargo.toml", header), "{header}");
    }
}

fn src(name: &str) -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(name)).unwrap()
}

/// The span a step's CPU is read across holds the `Ready` trace and the
/// segment, whose ready-set steps ask their bound inside it (S1b design §8):
/// `c0`, then the `Ready` send, then the segment, then `c1`. The bootstrap's
/// trials dispatch through this same loop.
#[test]
fn a_dispatch_meters_its_ready_trace_and_its_segment() {
    let w = src("worker.rs");
    let at = |needle: &str| {
        w.find(needle)
            .unwrap_or_else(|| panic!("worker.rs no longer has {needle:?}"))
    };
    let order = [
        at("let c0 = meter::thread_cpu_ns();"),
        at("tag: Tag::Ready,"),
        at("self.segment(&mut r, &mut state, &mut edf, j, enter)"),
        at("let c1 = meter::thread_cpu_ns();"),
    ];
    assert!(order.is_sorted(), "{order:?}");
    assert_eq!(w.matches("fn drive(").count(), 1);
    assert!(w.contains("self.drive(BTreeMap::new(), &mut |_, _| {})"));
    assert!(w.contains("self.drive(facts, between)"));
}

/// A ready-set step's work is its units': the jobs borrow their set and
/// ring and move their facts, never cloning or taking what a run holds.
#[test]
fn ready_set_jobs_neither_clone_nor_take_what_they_read() {
    let w = src("worker.rs");
    let jobs = &w[w.find("    fn build(").unwrap()..w.find("\nfn bounded(").unwrap()];
    let r = src("ready.rs");
    let units = &r[r.find("pub struct Reads").unwrap()..r.find("pub struct ReadySet").unwrap()];
    for (name, text) in [("worker.rs", jobs), ("ready.rs", units)] {
        for banned in [".clone()", "Arc::clone", "mem::take(&mut r"] {
            assert!(!text.contains(banned), "{name}: {banned}");
        }
    }
}
