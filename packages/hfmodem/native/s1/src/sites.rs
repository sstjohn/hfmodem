// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The allocation inventory (S1b design §2.3, B3a): what the engine
//! allocates in each metered call, by call and request kind, and where.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::{
    harness::Session,
    meter::{Allocations, Site},
};

/// A metered call and its request's kind ("-" for calls without one).
pub type Row = (&'static str, &'static str);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub calls: u64,
    pub allocations: Allocations,
}

/// The engine's allocations in a session's metered calls, by call and kind.
pub fn tally(s: &Session) -> BTreeMap<Row, Tally> {
    let mut out = BTreeMap::<Row, Tally>::new();
    for r in &s.records {
        let kind = s.info[r.job as usize].request.map_or("-", |q| q.1);
        let t = out.entry((r.call.name(), kind)).or_default();
        t.calls += 1;
        t.allocations.count += u64::from(r.allocations);
        t.allocations.bytes += r.allocated_bytes;
    }
    out
}

pub fn tally_json(t: &BTreeMap<Row, Tally>) -> Value {
    t.iter()
        .map(|((call, kind), t)| {
            (
                format!("{call}/{kind}"),
                json!({"calls": t.calls, "count": t.allocations.count, "bytes": t.allocations.bytes}),
            )
        })
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// A source frame of this tree, `engine/src/...:line` or `s1/src/...:line`,
/// other than the allocator's and the binary's. Backtraces name this tree's
/// files relative to the workspace (`./engine/src/...`) or absolutely.
fn ours(at: &str) -> Option<String> {
    let mut parts = at.trim().rsplitn(3, ':');
    let _column = parts.next()?;
    let line = parts.next()?;
    let path = parts.next()?;
    let i = ["engine/src/", "s1/src/"]
        .iter()
        .filter_map(|root| path.find(root))
        .find(|&i| i == 0 || path[..i].ends_with('/'))?;
    let path = &path[i..];
    // LTO can file an inlined dependency's frame under the crate root.
    let skip =
        ["s1/src/meter.rs", "s1/src/lib.rs"].contains(&path) || path.starts_with("s1/src/bin/");
    (!skip).then(|| format!("{path}:{line}"))
}

/// A resolved backtrace's site: its innermost frame in this tree, and the
/// nearest caller in this tree at another line.
pub fn site_of(backtrace: &str) -> String {
    let mut frames = backtrace
        .lines()
        .filter_map(|l| l.trim_start().strip_prefix("at "))
        .filter_map(ours);
    let Some(site) = frames.next() else {
        return "outside the tree".into();
    };
    match frames.find(|f| *f != site) {
        Some(caller) => format!("{site} < {caller}"),
        None => site,
    }
}

#[derive(Default)]
struct Entry {
    allocations: BTreeMap<String, Allocations>,
    frees: BTreeMap<String, u64>,
    largest: u64,
    live_max: u64,
}

/// Sites over several passes, each with its allocations and frees by call
/// and kind, its largest allocation and the most it held live at once.
#[derive(Default)]
pub struct Inventory(BTreeMap<String, Entry>);

impl Inventory {
    pub fn add(&mut self, sites: Vec<(String, Site)>, s: &Session) {
        let row = |(call, job): (&str, u32)| {
            if call.is_empty() {
                return "outside".to_owned();
            }
            let kind = s.info.get(job as usize).and_then(|i| i.request);
            format!("{call}/{}", kind.map_or("-", |q| q.1))
        };
        for (name, site) in sites {
            let e = self.0.entry(name).or_default();
            for (label, a) in site.allocations {
                let t = e.allocations.entry(row(label)).or_default();
                t.count += a.count;
                t.bytes += a.bytes;
            }
            for (label, n) in site.frees {
                *e.frees.entry(row(label)).or_default() += n;
            }
            e.largest = e.largest.max(site.largest);
            e.live_max = e.live_max.max(site.live_max);
        }
    }

    pub fn json(&self) -> Value {
        self.0
            .iter()
            .map(|(name, e)| {
                (
                    name.clone(),
                    json!({
                        "allocations": e.allocations.iter()
                            .map(|(k, a)| (k.clone(), json!({"count": a.count, "bytes": a.bytes})))
                            .collect::<serde_json::Map<_, _>>(),
                        "frees": e.frees,
                        "largest_bytes": e.largest,
                        "live_max": e.live_max,
                    }),
                )
            })
            .collect::<serde_json::Map<_, _>>()
            .into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_site_is_the_innermost_frame_in_the_tree_and_its_caller() {
        let bt = "   0: hfmodem_s1::meter::Trace::alloc
             at ./s1/src/meter.rs:150:20
   1: <hfmodem_s1::meter::Counting as core::alloc::global::GlobalAlloc>::alloc
             at ./s1/src/bin/hfmodem-s1a.rs:37:1
   1: alloc::raw_vec::finish_grow
             at /rustc/abc/library/alloc/src/raw_vec.rs:10:5
   2: hfmodem_engine::p1::prepare
             at /x/native/engine/src/p1/mod.rs:373:21
   3: hfmodem_engine::p1::prepare
             at /x/native/engine/src/p1/mod.rs:373:21
   4: hfmodem_engine::p1::read
             at /x/native/engine/src/p1/mod.rs:507:9
   5: hfmodem_s1::harness::pass
             at ./s1/src/harness.rs:880:7";
        assert_eq!(
            site_of(bt),
            "engine/src/p1/mod.rs:373 < engine/src/p1/mod.rs:507"
        );
        assert_eq!(site_of(""), "outside the tree");
    }
}
