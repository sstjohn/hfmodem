// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::{fs, path::Path};

use hfmodem_engine::{boundary::RxKind, p1::UnitPolicy};
use serde_json::Value;

/// The rule each k was derived by: k of the kind's largest recurring unit,
/// cold passes included, within half the 2 ms segment bound.
const HALF_BUDGET_NS: u64 = 1_000_000;

/// Every committed development inventory measured the frozen policy and saw
/// no whole step past k polls (S1b design §2.3). macOS, the timing authority,
/// admits it by the rule its k came from. The guest's thread clock counts the
/// time its host deschedules it, which lands on its most frequent units, so
/// its inventory is recorded and not admitted.
#[test]
fn the_fixed_policy_is_the_one_its_inventories_admit() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/units");
    let policy = UnitPolicy::FIXED_KIND_K_V2;
    assert_eq!(UnitPolicy::FIXED, [policy]);
    let mut hosts = Vec::new();
    for entry in fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "json") {
            continue;
        }
        let v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(v["schema"], "hfmodem-s1b-unit-inventory-v1");
        assert_eq!(v["evidence_class"], "development");
        assert_eq!(v["passes"], "cold");
        let authority = v["platform"]["os"] == "macos";
        for kind in RxKind::ALL {
            let at = &v["kinds"][kind.name()];
            let p = &at["policies"][policy.id];
            let k = u64::from(policy.k(kind).get());
            assert_eq!(p["k"], k, "{} {}", path.display(), kind.name());
            let largest = at["largest_recurring"]["cpu_recurring_ns"]
                .as_u64()
                .unwrap();
            assert!(
                !authority || k * largest <= HALF_BUDGET_NS,
                "{} {}: {k} × {largest} ns",
                path.display(),
                kind.name()
            );
            assert!(p["whole_steps"]["polls_max"].as_u64().unwrap() <= k);
        }
        hosts.push(path.file_stem().unwrap().to_owned());
    }
    hosts.sort();
    assert_eq!(hosts, ["hfmodem-ci", "macos"]);
}
