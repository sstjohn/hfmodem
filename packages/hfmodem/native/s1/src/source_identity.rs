// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The source a build compiles, taken by the build script (S1b design §3.2):
//! the native tree's committed tree object plus its uncommitted and
//! untracked files, or the files themselves in an unversioned distribution.
//! Shared by `build.rs` and its tests.
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

pub struct Source {
    pub revision: String,
    /// Known uncommitted or untracked files under `native`; false without HEAD.
    pub dirty: bool,
    /// Git's hash of the tree object and the uncommitted state: equal for
    /// equal sources under `native`, whatever else the checkout holds.
    pub identity: String,
    /// Every file the identity reads, for cargo to rerun the script on.
    pub inputs: Vec<PathBuf>,
}

fn git(dir: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    out.status.success().then_some(out.stdout)
}

fn text(dir: &Path, args: &[&str]) -> Option<String> {
    let out = git(dir, args)?;
    Some(String::from_utf8(out).ok()?.trim().to_owned())
}

fn paths(dir: &Path, args: &[&str]) -> Option<Vec<String>> {
    let out = String::from_utf8(git(dir, args)?).ok()?;
    Some(
        out.split('\0')
            .filter(|p| !p.is_empty())
            .map(str::to_owned)
            .collect(),
    )
}

/// `None` if the source cannot be read. Without a committed HEAD, hash the
/// files as a Git tree. `scratch` holds the checkout state for Git to hash.
pub fn of(native: &Path, scratch: &Path) -> Option<Source> {
    let committed =
        text(native, &["rev-parse", "HEAD"]).zip(text(native, &["rev-parse", "HEAD:./"]));
    let Some((revision, tree)) = committed else {
        let mut inputs = Vec::new();
        let tree = file_tree(native, native, &mut inputs)??;
        return Some(Source {
            revision: "unversioned".into(),
            dirty: false,
            identity: hex(&object("blob", format!("tree {}\n", hex(&tree)).as_bytes())),
            inputs,
        });
    };
    let mut state = format!("tree {tree}\n").into_bytes();
    let diff = git(native, &["diff", "HEAD", "--binary", "--", "."])?;
    let mut dirty = !diff.is_empty();
    state.extend(diff);
    let untracked = paths(
        native,
        &[
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            ".",
        ],
    )?;
    dirty |= !untracked.is_empty();
    for p in &untracked {
        let blob = text(native, &["hash-object", "--", p])?;
        state.extend(format!("untracked {p} {blob}\n").bytes());
    }
    let file = scratch.join("source-state");
    fs::write(&file, &state).ok()?;
    let identity = text(
        native,
        &["hash-object", "--no-filters", "--", file.to_str()?],
    )?;
    let head = text(native, &["rev-parse", "--symbolic-full-name", "HEAD"])?;
    let mut inputs: Vec<PathBuf> = paths(native, &["ls-files", "-z", "--", "."])?
        .into_iter()
        .chain(untracked)
        .map(|p| native.join(p))
        .collect();
    // A detached HEAD names no branch ref.
    let branch = head.starts_with("refs/").then_some(head.as_str());
    for g in ["HEAD", "index", "packed-refs"].into_iter().chain(branch) {
        inputs.push(native.join(text(native, &["rev-parse", "--git-path", g])?));
    }
    Some(Source {
        revision,
        dirty,
        identity,
        inputs,
    })
}

fn ignored(relative: &Path, directory: bool) -> bool {
    let name = relative.file_name().unwrap().to_string_lossy();
    // The root .gitignore's rules that can match under native, plus Git metadata.
    matches!(name.as_ref(), ".git" | ".DS_Store" | ".venv")
        || name.ends_with(".pyc")
        || (directory
            && (matches!(name.as_ref(), "__pycache__" | "build" | "captures" | "logs")
                || name == concat!(".cl", "aude")
                || name.ends_with(".egg-info")
                || [
                    "target",
                    "s1/target",
                    "s1b/target",
                    "p4long/target",
                    "tablefit/target",
                ]
                .iter()
                .any(|p| relative == Path::new(p))))
}

#[cfg(unix)]
fn executable(metadata: &fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    metadata.permissions().mode() & 0o100 != 0
}

#[cfg(not(unix))]
fn executable(_: &fs::Metadata) -> bool {
    false
}

/// An empty directory contributes no entry: Git tracks files, not directories.
fn file_tree(root: &Path, dir: &Path, inputs: &mut Vec<PathBuf>) -> Option<Option<[u8; 20]>> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).ok()?;
        let directory = metadata.is_dir();
        if ignored(path.strip_prefix(root).ok()?, directory) {
            continue;
        }
        let (mode, oid) = if directory {
            let Some(tree) = file_tree(root, &path, inputs)? else {
                continue;
            };
            ("40000", tree)
        } else if metadata.is_file() {
            let blob = object("blob", &fs::read(&path).ok()?);
            inputs.push(path);
            (
                if executable(&metadata) {
                    "100755"
                } else {
                    "100644"
                },
                blob,
            )
        } else {
            return None;
        };
        let name = entry.file_name().as_encoded_bytes().to_vec();
        let mut sort = name.clone();
        if directory {
            sort.push(b'/');
        }
        entries.push((sort, name, mode, oid));
    }
    if entries.is_empty() && root != dir {
        return Some(None);
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut bytes = Vec::new();
    for (_, name, mode, oid) in entries {
        bytes.extend_from_slice(mode.as_bytes());
        bytes.push(b' ');
        bytes.extend(name);
        bytes.push(0);
        bytes.extend(oid);
    }
    Some(Some(object("tree", &bytes)))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Git object SHA-1, including its type/length header. Kept dependency-free so
/// the build script and tests use the same implementation without a host tool.
fn object(kind: &str, bytes: &[u8]) -> [u8; 20] {
    let mut message = format!("{kind} {}\0", bytes.len()).into_bytes();
    message.extend_from_slice(bytes);
    let bits = (message.len() as u64) * 8;
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bits.to_be_bytes());
    let mut hash = [
        0x67452301u32,
        0xefcdab89,
        0x98badcfe,
        0x10325476,
        0xc3d2e1f0,
    ];
    for block in message.chunks_exact(64) {
        let mut words = [0u32; 80];
        for (word, bytes) in words.iter_mut().zip(block.chunks_exact(4)) {
            *word = u32::from_be_bytes(bytes.try_into().unwrap());
        }
        for i in 16..80 {
            words[i] = (words[i - 3] ^ words[i - 8] ^ words[i - 14] ^ words[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = hash;
        for (i, word) in words.into_iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5a827999),
                20..=39 => (b ^ c ^ d, 0x6ed9eba1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc),
                _ => (b ^ c ^ d, 0xca62c1d6),
            };
            let next = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = next;
        }
        for (h, value) in hash.iter_mut().zip([a, b, c, d, e]) {
            *h = h.wrapping_add(value);
        }
    }
    let mut digest = [0; 20];
    for (out, word) in digest.chunks_exact_mut(4).zip(hash) {
        out.copy_from_slice(&word.to_be_bytes());
    }
    digest
}
