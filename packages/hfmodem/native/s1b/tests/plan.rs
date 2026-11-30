// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The episode lowered to its job table (S1b design §3.2), on the generated
//! clean IRS episode: S by the output map, and control interleavings lowered
//! only where their line acts on the read it follows.
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};

use hfmodem_engine::boundary::{MonoNs, RequestId, SampleMap};
use hfmodem_s1::{
    bounds,
    fixture::{
        Op,
        s1b::{Interleaving, builds_set},
    },
    harness::{self, Loaded},
};
use hfmodem_s1b::plan::{self, Work};
use serde_json::Value;

fn clean_irs() -> Loaded {
    let root = |k: &str| PathBuf::from(env::var_os(k).unwrap_or_else(|| panic!("{k} must be set")));
    let (fixtures, data) = (root("HFMODEM_S1_FIXTURES"), root("HFMODEM_S1_DATA"));
    let dir = fs::read_dir(&fixtures)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|d| {
            let Ok(bytes) = fs::read(d.join("manifest.json")) else {
                return false;
            };
            let m: Value = serde_json::from_slice(&bytes).unwrap();
            m["kind"] == "s1b"
                && m["fault_script"].is_null()
                && m["data"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|x| x["name"] == "irs.wav")
        })
        .expect("a clean IRS S1b episode");
    harness::load_paced(&dir, Path::new(&data)).unwrap()
}

fn maps(l: &Loaded, capture_ns: i64, output_ns: i64) -> (SampleMap, SampleMap) {
    let c = l.fixture.s1b.as_ref().unwrap().calibrations[0];
    let at = |m: SampleMap, ns: i64| SampleMap {
        origin_ns: MonoNs(m.origin_ns.0 + ns),
        ..m
    };
    (at(c.capture_map, capture_ns), at(c.output_map, output_ns))
}

#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn s_is_placed_by_the_output_map() {
    let l = clean_irs();
    let (capture, output) = maps(&l, 1_000, 7_000_000);
    let p = plan::plan(&l, &capture, &output, 9, l.fixture.manifest.horizon_sample).unwrap();
    let s1b = l.fixture.s1b.as_ref().unwrap();
    assert!(!p.sets.is_empty());
    for set in &p.sets {
        let opp = s1b
            .ledger
            .opportunities
            .iter()
            .find(|o| o.opportunity_id.raster_index == set.opportunity.raster_index)
            .unwrap();
        let g = s1b.ledger.geometry[&opp.geometry_id.unwrap()];
        assert_eq!(set.s_ns, Some(g.s_ns + output.origin_ns.0));
    }
}

/// The first request whose next control is its own commit, and that line.
fn request_then_commit(l: &Loaded) -> (RequestId, usize) {
    let script = &l.fixture.script;
    for (i, line) in script.iter().enumerate() {
        let Op::Request(r) = &line.op else { continue };
        let next = script[i + 1..]
            .iter()
            .position(|x| !matches!(x.op, Op::Block { .. } | Op::UOp { .. }))
            .map(|n| i + 1 + n);
        if let Some(n) = next
            && script[n].op == Op::Commit(r.id)
        {
            return (r.id, n);
        }
    }
    panic!("no request followed by its own commit");
}

fn lowered(l: &Loaded) -> Result<plan::Plan, String> {
    let (capture, output) = maps(l, 0, 0);
    plan::plan(l, &capture, &output, 9, l.fixture.manifest.horizon_sample)
}

fn interleave(l: &mut Loaded, request: RequestId, line: usize, reset: bool) {
    let seq = l.fixture.script[line].seq;
    l.fixture.s1b.as_mut().unwrap().interleavings = vec![Interleaving {
        script_seq: seq,
        request,
        after_unit: 8,
        reset,
    }];
}

#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn an_interleaving_lowers_only_onto_the_line_that_aborts_the_read_it_follows() {
    let mut l = clean_irs();
    let (id, line) = request_then_commit(&l);
    // A cancel action naming a commit line.
    interleave(&mut l, id, line, false);
    let e = lowered(&l).err().unwrap();
    assert!(e.contains("is not a cancel of"), "{e}");
    // A reset action naming it.
    interleave(&mut l, id, line, true);
    assert!(lowered(&l).err().unwrap().contains("is not a reset of"));
    // As a cancel of the read it follows, it lowers.
    l.fixture.script[line].op = Op::Cancel(id);
    interleave(&mut l, id, line, false);
    let p = lowered(&l).unwrap();
    let x = p.interleaves[0];
    assert_eq!(p.work[x.control], Work::Cancel(id));
    assert!(!p.specs[x.control].deps.contains(&x.read));
    assert_eq!(p.specs[x.control].early, 1);
    let behind: Vec<usize> = (0..p.specs.len())
        .filter(|&j| p.specs[j].deps.contains(&x.control))
        .collect();
    assert!(!behind.is_empty());
    assert!(behind.iter().all(|&j| p.specs[j].deps.contains(&x.read)));
    // A cancel line further down the chain is not the read's next control.
    let later = l.fixture.script[line + 1..]
        .iter()
        .position(|x| matches!(x.op, Op::Commit(_)))
        .map(|n| line + 1 + n)
        .unwrap();
    l.fixture.script[later].op = Op::Cancel(id);
    interleave(&mut l, id, later, false);
    let e = lowered(&l).err().unwrap();
    assert!(e.contains("is not the next control after"), "{e}");
}

/// The plan's sets are exactly the bindings `builds_set` accepts, as the
/// bootstrap counts them (S1b design §8): over the whole script, after a
/// binding is emptied of rows, and under a smoke horizon, which drops each
/// set whose read it cuts.
#[test]
#[ignore = "needs generated fixtures: set HFMODEM_S1_FIXTURES and HFMODEM_S1_DATA, run with --ignored"]
fn the_plan_s_sets_are_those_the_bootstrap_counts() {
    let mut l = clean_irs();
    let full = lowered(&l).unwrap().sets.len();
    assert!(full > 0);
    assert_eq!(full, bounds::sets(&l.fixture));

    // Under a smoke horizon, a set is planned only if each of its reads
    // ends inside it.
    let rows = l.fixture.plans.as_ref().unwrap().0.clone();
    let bindings = l.fixture.s1b.as_ref().unwrap().plans.bindings.clone();
    let ends: BTreeMap<RequestId, i64> = l
        .fixture
        .script
        .iter()
        .filter_map(|x| match &x.op {
            Op::Request(r) => Some((r.id, r.support.end())),
            _ => None,
        })
        .collect();
    // One sample short of the end of the earliest-ending set's last read:
    // that set's read is cut, so at least that set drops.
    let set_end = |b: &&hfmodem_s1::fixture::s1b::Binding| {
        b.row_order
            .iter()
            .map(|id| {
                ends[&rows
                    .iter()
                    .find(|r| r.plan_id == *id)
                    .unwrap()
                    .required_request]
            })
            .max()
            .unwrap()
    };
    let cut = bindings
        .iter()
        .filter(|b| builds_set(b, &rows, |id| ends.contains_key(id)))
        .map(|b| set_end(&b))
        .min()
        .unwrap()
        - 1;
    let mut dropped = false;
    for horizon in [440_000, cut] {
        let (capture, output) = maps(&l, 0, 0);
        let p = plan::plan(&l, &capture, &output, 9, horizon).unwrap();
        let inside = bindings
            .iter()
            .filter(|b| builds_set(b, &rows, |id| ends.get(id).is_some_and(|&e| e <= horizon)))
            .count();
        assert_eq!(p.sets.len(), inside, "horizon {horizon}");
        dropped |= inside < full;
    }
    assert!(dropped, "no horizon dropped a set");

    // A binding emptied of rows builds no set in the plan or the count.
    let s1b = l.fixture.s1b.as_mut().unwrap();
    let first = s1b
        .plans
        .bindings
        .iter()
        .position(|b| !b.row_order.is_empty())
        .unwrap();
    s1b.plans.bindings[first].row_order.clear();
    let emptied = lowered(&l).unwrap().sets.len();
    assert_eq!(emptied, full - 1);
    assert_eq!(bounds::sets(&l.fixture), emptied);
    let ready = bounds::needs(&l.fixture).iter().any(|n| n.kind.is_none());
    assert_eq!(ready, emptied > 0);
}
