// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::{fs, path::Path};

/// Identifier tokens and punctuation of Rust source, comments and literals
/// dropped, so a grouped, renamed or aliased import cannot hide a name.
fn tokens(src: &str) -> Vec<String> {
    let b = src.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        let c = b[i];
        if b[i..].starts_with(b"//") {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i..].starts_with(b"/*") {
            let mut depth = 0;
            while i < b.len() {
                if b[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
        } else if c == b'\'' && b.get(i + 2) == Some(&b'\'') {
            i += 3;
        } else if c == b'\'' && b.get(i + 1) == Some(&b'\\') {
            i += 2;
            while i < b.len() && b[i] != b'\'' {
                i += 1;
            }
            i += 1;
        } else if c == b'"' {
            let start = i;
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i += 1;
            out.push(src[start..i.min(b.len())].to_owned());
        } else if c.is_ascii_alphanumeric() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let hashes = b[i..].iter().take_while(|&&h| h == b'#').count();
            if matches!(&src[start..i], "r" | "br") && b.get(i + hashes) == Some(&b'"') {
                let close = format!("\"{}", "#".repeat(hashes));
                let body = i + hashes + 1;
                i = src[body..]
                    .find(&close)
                    .map_or(b.len(), |at| body + at + close.len());
            }
            out.push(src[start..i].to_owned());
        } else {
            if !c.is_ascii_whitespace() {
                out.push((c as char).to_string());
            }
            i += 1;
        }
    }
    out
}

fn shipped(src: &str) -> &str {
    src.split("\n#[cfg(test)]\nmod ").next().unwrap()
}

fn read(rel: &str) -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)).unwrap()
}

fn device_names(file: &str) -> Vec<String> {
    const DEVICE: [&str; 12] = [
        "fs",
        "os",
        "net",
        "libc",
        "ffi",
        "process",
        "File",
        "OpenOptions",
        "TcpStream",
        "UdpSocket",
        "UnixStream",
        "Command",
    ];
    tokens(&read(file))
        .into_iter()
        .filter(|t| DEVICE.contains(&t.as_str()) || t.contains("/dev"))
        .collect()
}

#[test]
fn key_and_output_fakes_cannot_name_a_device() {
    for file in ["src/fake/key.rs", "src/fake/output.rs"] {
        assert_eq!(device_names(file), Vec::<String>::new(), "{file}");
        let t = tokens(&read(file));
        assert!(
            !t.windows(2).any(|w| w == [":", "*"]) && !t.iter().any(|t| t == "extern"),
            "{file}: glob or extern import"
        );
    }
}

#[test]
fn output_does_not_reach_the_key_module() {
    let t = tokens(&read("src/fake/output.rs"));
    let reach: Vec<_> = t
        .iter()
        .filter(|t| matches!(t.as_str(), "key" | "fake" | "super") || t.starts_with("Key"))
        .collect();
    assert!(reach.is_empty(), "{reach:?}");
}

#[test]
fn the_token_scan_sees_through_grouped_and_aliased_imports() {
    let t = tokens("use std::{fs, os};\nuse super::key as k; // fs\nlet s = \"/dev/null\";");
    for name in ["fs", "os", "key", "\"/dev/null\""] {
        assert!(t.iter().any(|x| x == name), "{name}");
    }
    assert_eq!(t.iter().filter(|x| *x == "fs").count(), 1);
    let t = tokens("let a = r#\"say \"hi\" fs\"#; let b = r\"x\"; use std::os;");
    assert_eq!(t.iter().filter(|x| *x == "fs").count(), 0);
    assert!(t.iter().any(|x| x == "os"));
    assert!(t.iter().any(|x| x == "r#\"say \"hi\" fs\"#"));
}

fn check_tree(dir: &Path) {
    for entry in fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            check_tree(&p);
            continue;
        }
        // Unit tests may use threads; the shipped code may not.
        let text = fs::read_to_string(&p).unwrap();
        let hits: Vec<_> = tokens(shipped(&text))
            .into_iter()
            .filter(|t| matches!(t.as_str(), "thread" | "spawn" | "rayon" | "tokio"))
            .collect();
        assert!(hits.is_empty(), "{}: {hits:?}", p.display());
    }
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

#[test]
fn unsafe_code_and_libc_live_only_in_the_meter() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_files(&root.join("src"), &mut files);
    files.push(root.join("build.rs"));
    let meter = root.join("src/meter.rs");
    for f in files {
        let t = tokens(&fs::read_to_string(&f).unwrap());
        let named = t.iter().any(|t| t == "unsafe" || t == "libc");
        assert_eq!(named, f == meter, "{}", f.display());
    }
}

#[test]
fn the_engine_is_unsafe_only_for_neon_and_sincos() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    let allowed = [
        src.join("receive/p1_neon.rs"),
        src.join("receive/sincos.rs"),
    ];
    for f in files {
        let named = tokens(&fs::read_to_string(&f).unwrap())
            .iter()
            .any(|t| t == "unsafe" || t == "libc");
        assert_eq!(named, allowed.contains(&f), "{}", f.display());
    }
}

/// A manifest's `[header]` section as sorted `key = value` settings.
fn section(manifest: &str, header: &str) -> Vec<String> {
    let mut out: Vec<String> = read(manifest)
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

#[test]
fn the_harness_measures_the_shipped_release_profile() {
    let shipped = section("../Cargo.toml", "[profile.release]");
    assert!(shipped.contains(&"lto = true".to_owned()), "{shipped:?}");
    assert_eq!(section("Cargo.toml", "[profile.release]"), shipped);
    assert_eq!(
        section("Cargo.toml", "[profile.dev.package.hfmodem-engine]"),
        section("../Cargo.toml", "[profile.dev.package.hfmodem-engine]")
    );
}

#[test]
fn engine_and_s1_spawn_no_threads() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    check_tree(&root.join("src"));
    check_tree(&root.join("../engine/src"));
}
