// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
mod common;
#[path = "../src/source_identity.rs"]
mod source_identity;

use common::Temp;
use std::{fs, path::Path, process::Command};

fn git(repo: &Path, args: &[&str]) {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &to.join(entry.file_name()));
        } else {
            fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
}

fn checkout(temp: &Temp) -> std::path::PathBuf {
    let repo = temp.0.join("repo");
    let native = repo.join("packages/hfmodem/native");
    fs::create_dir_all(native.join("a/sub")).unwrap();
    fs::write(native.join("a/sub/lib.rs"), "pub fn f() {}\n").unwrap();
    fs::write(native.join("a.c"), "before directory\n").unwrap();
    fs::write(native.join("a0"), "after directory\n").unwrap();
    fs::write(
        native.join("binary"),
        (0..=255).cycle().take(1025).collect::<Vec<u8>>(),
    )
    .unwrap();
    fs::write(native.join("run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(native.join("run.sh"), fs::Permissions::from_mode(0o755)).unwrap();
    }
    git(&repo, &["init", "-q"]);
    git(&repo, &["add", "."]);
    git(&repo, &["commit", "-q", "-m", "native sources"]);
    native
}

#[test]
fn a_native_copy_without_git_has_the_clean_checkouts_identity() {
    let temp = Temp::new();
    let native = checkout(&temp);
    let checkout = source_identity::of(&native, &temp.0).unwrap();
    assert!(!checkout.dirty);
    let drop = temp.0.join("drop/native");
    copy_tree(&native, &drop);
    fs::create_dir(drop.join("empty")).unwrap();
    let copied = source_identity::of(&drop, &temp.0).expect("identity without .git");
    assert_eq!(copied.identity, checkout.identity);
    assert_eq!(copied.revision, "unversioned");
    assert_eq!(copied.inputs.len(), 5);
    for relative in ["a/sub/lib.rs", "a.c", "a0", "binary", "run.sh"] {
        assert!(copied.inputs.contains(&drop.join(relative)), "{relative}");
    }
}

#[test]
fn editing_a_native_copy_changes_its_identity() {
    let temp = Temp::new();
    let native = checkout(&temp);
    let drop = temp.0.join("drop/native");
    copy_tree(&native, &drop);
    let clean = source_identity::of(&drop, &temp.0).unwrap();
    fs::write(drop.join("a/sub/lib.rs"), "pub fn edited() {}\n").unwrap();
    let edited = source_identity::of(&drop, &temp.0).unwrap();
    assert_ne!(edited.identity, clean.identity);
    assert!(edited.inputs.contains(&drop.join("a/sub/lib.rs")));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(drop.join("run.sh"), fs::Permissions::from_mode(0o644)).unwrap();
        assert_ne!(
            source_identity::of(&drop, &temp.0).unwrap().identity,
            edited.identity
        );
    }
}

#[test]
fn a_native_copy_below_an_unrelated_checkout_has_its_own_identity() {
    let temp = Temp::new();
    let native = checkout(&temp);
    let clean = source_identity::of(&native, &temp.0).unwrap();
    let drop = temp.0.join("repo/working/drop/native");
    copy_tree(&native, &drop);
    let copied = source_identity::of(&drop, &temp.0).unwrap();
    assert_eq!(copied.identity, clean.identity);
    assert_eq!(copied.revision, "unversioned");
}

#[cfg(unix)]
#[test]
fn native_file_modes_follow_gits_owner_execute_bit() {
    use std::os::unix::fs::PermissionsExt;
    let temp = Temp::new();
    let native = checkout(&temp);
    fs::set_permissions(native.join("run.sh"), fs::Permissions::from_mode(0o654)).unwrap();
    git(
        &temp.0.join("repo"),
        &["commit", "-q", "-am", "owner cannot execute"],
    );
    let clean = source_identity::of(&native, &temp.0).unwrap();
    assert!(!clean.dirty);
    let drop = temp.0.join("drop/native");
    copy_tree(&native, &drop);
    assert_eq!(
        source_identity::of(&drop, &temp.0).unwrap().identity,
        clean.identity
    );
}

#[test]
fn an_unborn_qualification_index_has_the_clean_checkouts_identity() {
    let temp = Temp::new();
    let native = checkout(&temp);
    let clean = source_identity::of(&native, &temp.0).unwrap();
    let snapshot = temp.0.join("snapshot");
    let drop = snapshot.join("packages/hfmodem/native");
    copy_tree(&native, &drop);
    git(&snapshot, &["init", "-q"]);
    git(&snapshot, &["add", "."]);
    let copied = source_identity::of(&drop, &temp.0).expect("identity without a commit");
    assert_eq!(copied.identity, clean.identity);
    assert_eq!(copied.revision, "unversioned");
}

#[test]
fn a_native_copy_excludes_only_the_native_ignore_rules() {
    let temp = Temp::new();
    let native = checkout(&temp);
    let drop = temp.0.join("drop/native");
    copy_tree(&native, &drop);
    let clean = source_identity::of(&drop, &temp.0).unwrap();
    for dir in [
        "target",
        "s1/target",
        "s1b/target",
        "p4long/target",
        "tablefit/target",
        "a/__pycache__",
        "a/build",
        "a/captures",
        "a/logs",
        concat!("a/.cl", "aude"),
        "a/pkg.egg-info",
        "a/.venv",
    ] {
        fs::create_dir_all(drop.join(dir)).unwrap();
        fs::write(drop.join(dir).join("ignored"), "generated\n").unwrap();
    }
    for file in ["a/.DS_Store", "a/generated.pyc"] {
        fs::write(drop.join(file), "generated\n").unwrap();
    }
    let ignored = source_identity::of(&drop, &temp.0).unwrap();
    assert_eq!(ignored.identity, clean.identity);
    assert_eq!(ignored.inputs.len(), clean.inputs.len());
    for file in [
        "a/target/kept",
        "a/__pycache__",
        "a/pkg.egg-info",
        "a/build",
        "a/captures",
        "a/logs",
        concat!("a/.cl", "aude"),
    ] {
        let path = drop.join(file);
        if path.is_dir() {
            fs::remove_dir_all(&path).unwrap();
        }
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "tracked\n").unwrap();
        assert_ne!(
            source_identity::of(&drop, &temp.0).unwrap().identity,
            clean.identity
        );
        fs::remove_file(path).unwrap();
    }
}
