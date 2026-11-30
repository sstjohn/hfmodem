// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Generates decimal references on macOS without running the test harness.
#[path = "../test-support/fingerprint.rs"]
mod fingerprint;
#[path = "../tests/p1_golden.rs"]
mod p1_golden;
#[path = "../test-support/sincos_reference.rs"]
mod sincos_reference;

fn main() {
    assert!(
        cfg!(target_os = "macos"),
        "generate the shared reference on macOS"
    );
    let overwrite = std::env::args().skip(1).eq(["--overwrite"]);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let p1 = root.join("tests/p1_golden.txt");
    let sincos = root.join("test-support/sincos_reference.txt");
    let outputs = root.join("../s1/tests/outputs_float_references.txt");
    assert!(
        overwrite || (!p1.exists() && !sincos.exists() && !outputs.exists()),
        "references already exist; use --overwrite explicitly"
    );
    let mut f = fingerprint::Fingerprint::new();
    for angle in sincos_reference::angles() {
        let (sin, cos) = hfmodem_engine::receive::sincos::sin_cos(angle);
        f.push(sin);
        f.push(cos);
    }
    let p1_values = p1_golden::references();
    let mut output_values = String::new();
    for (name, values) in [
        ("bounded-profile", vec![1.0, 2.0, 3.0]),
        (
            "large-profile",
            (0..3)
                .flat_map(|_| (0..20_000).map(|i| f64::from(i) * 0.37))
                .collect(),
        ),
        (
            "large-rolling",
            (0..1000).flat_map(|_| [0.5, 1.0, 2.0, 3.0]).collect(),
        ),
    ] {
        let mut f = fingerprint::Fingerprint::new();
        for v in values {
            f.push(v);
        }
        output_values.push_str(&format!("{name} {}\n", f.line()));
    }
    std::fs::write(outputs, output_values).unwrap();
    std::fs::write(p1, p1_values).unwrap();
    std::fs::write(sincos, f.line() + "\n").unwrap();
}
