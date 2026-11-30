// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The unit inventory (S1b design §2.3): the steps a pass makes, by kind,
//! with each one-poll step filed under the stage and checkpoint it ended at,
//! and the largest CPU and wall time of each.
//!
//! Every repeat of a pass runs the same units from forgotten FFT plans, so a
//! cost a unit truly has, cold costs included, recurs in each; a stall from
//! outside the thread, such as a vCPU the host descheduled, lands in one.
//! `recurring_ns` is the smallest of a unit's per-repeat maxima.

use std::collections::BTreeMap;

use serde_json::{Value, json};

pub type At = Option<(&'static str, u32)>;

/// One metered step: where the read stood before it and after it (`None`
/// once the verdict is out), what it cost and how many driver polls it made.
pub struct Step {
    pub kind: &'static str,
    pub from: Option<(usize, At)>,
    pub to: Option<(usize, At)>,
    pub cpu_ns: u64,
    pub wall_ns: u64,
    pub polls: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Max {
    pub n: u64,
    pub cpu_ns: u64,
    pub wall_ns: u64,
    pub polls: u64,
    pub recurring_ns: u64,
}

impl Max {
    fn add(&mut self, cpu_ns: u64, wall_ns: u64, polls: u64) {
        self.n += 1;
        self.cpu_ns = self.cpu_ns.max(cpu_ns);
        self.wall_ns = self.wall_ns.max(wall_ns);
        self.polls = self.polls.max(polls);
    }

    fn merge(&mut self, o: &Self) {
        self.n += o.n;
        self.cpu_ns = self.cpu_ns.max(o.cpu_ns);
        self.wall_ns = self.wall_ns.max(o.wall_ns);
        self.polls = self.polls.max(o.polls);
    }

    fn json(&self) -> Value {
        json!({"n": self.n, "cpu_max_ns": self.cpu_ns, "cpu_recurring_ns": self.recurring_ns,
            "wall_max_ns": self.wall_ns, "polls_max": self.polls})
    }
}

/// A unit: one poll, filed by kind, the stage it ended in and the checkpoint
/// it ended at ("terminal" for the poll that ends the read).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Key {
    pub kind: &'static str,
    pub stage: usize,
    pub end: String,
}

#[derive(Clone, Debug, Default)]
pub struct Row {
    pub max: Max,
    /// Where the costliest one began.
    pub worst_from: String,
}

#[derive(Clone, Debug, Default)]
pub struct Units {
    pub units: BTreeMap<Key, Row>,
    /// Whole steps by kind, whatever their polls.
    pub steps: BTreeMap<&'static str, Max>,
    /// Every metered call by name, steps included.
    pub calls: BTreeMap<&'static str, Max>,
}

fn label(at: Option<(usize, At)>) -> String {
    match at {
        None => "terminal".into(),
        Some((_, None)) => "activation".into(),
        Some((_, Some((file, line)))) => {
            // Relative to the native tree, whatever checkout built it.
            let file = file.rsplit_once("native/").map_or(file, |(_, f)| f);
            format!("{file}:{line}")
        }
    }
}

impl Units {
    pub fn step(&mut self, s: Step) {
        self.steps
            .entry(s.kind)
            .or_default()
            .add(s.cpu_ns, s.wall_ns, s.polls);
        if s.polls != 1 {
            return;
        }
        // The terminal poll's stage is the one it began in.
        let stage = s.to.or(s.from).map_or(usize::MAX, |(stage, _)| stage);
        let key = Key {
            kind: s.kind,
            stage,
            end: match s.to {
                None => "terminal".into(),
                to => label(to),
            },
        };
        let row = self.units.entry(key).or_default();
        if s.cpu_ns >= row.max.cpu_ns {
            row.worst_from = label(s.from.or(Some((stage, None))));
        }
        row.max.add(s.cpu_ns, s.wall_ns, 1);
    }

    pub fn call(&mut self, name: &'static str, cpu_ns: u64) {
        self.calls.entry(name).or_default().add(cpu_ns, 0, 0);
    }

    pub fn merge(&mut self, o: &Self) {
        for (k, r) in &o.units {
            let row = self.units.entry(k.clone()).or_default();
            if r.max.cpu_ns >= row.max.cpu_ns {
                row.worst_from.clone_from(&r.worst_from);
            }
            row.max.merge(&r.max);
        }
        for (k, m) in &o.steps {
            self.steps.entry(k).or_default().merge(m);
        }
        for (k, m) in &o.calls {
            self.calls.entry(k).or_default().merge(m);
        }
    }

    /// The repeats merged, each maximum with its smallest per-repeat value.
    pub fn over(repeats: &[Self]) -> Self {
        let mut all = Self::default();
        for r in repeats {
            all.merge(r);
        }
        let least =
            |f: &dyn Fn(&Self) -> Option<u64>| repeats.iter().map(|r| f(r).unwrap_or(0)).min();
        for (k, row) in &mut all.units {
            row.max.recurring_ns = least(&|r| r.units.get(k).map(|r| r.max.cpu_ns)).unwrap_or(0);
        }
        for (k, m) in &mut all.steps {
            m.recurring_ns = least(&|r| r.steps.get(k).map(|m| m.cpu_ns)).unwrap_or(0);
        }
        for (k, m) in &mut all.calls {
            m.recurring_ns = least(&|r| r.calls.get(k).map(|m| m.cpu_ns)).unwrap_or(0);
        }
        all
    }

    /// Each kind's costliest unit, by `cost`.
    pub fn largest(&self, kind: &str, cost: impl Fn(&Max) -> u64) -> Option<(&Key, &Row)> {
        self.units
            .iter()
            .filter(|(k, _)| k.kind == kind)
            .max_by_key(|(_, r)| cost(&r.max))
    }

    pub fn rows_json(&self) -> Value {
        let mut rows: Vec<_> = self.units.iter().collect();
        rows.sort_by(|a, b| {
            (a.0.kind, std::cmp::Reverse(a.1.max.cpu_ns))
                .cmp(&(b.0.kind, std::cmp::Reverse(b.1.max.cpu_ns)))
        });
        rows.iter()
            .map(|(k, r)| {
                let mut v = r.max.json();
                v["kind"] = json!(k.kind);
                v["stage"] = json!(hfmodem_engine::receive::work::STAGES.get(k.stage));
                v["checkpoint"] = json!(k.end);
                v["worst_from"] = json!(r.worst_from);
                v.as_object_mut().unwrap().remove("polls_max");
                v
            })
            .collect()
    }

    pub fn steps_json(&self) -> Value {
        self.steps
            .iter()
            .map(|(k, m)| (k.to_string(), m.json()))
            .collect::<serde_json::Map<_, _>>()
            .into()
    }

    pub fn calls_json(&self) -> Value {
        self.calls
            .iter()
            .map(|(k, m)| {
                (
                    k.to_string(),
                    json!({"n": m.n, "cpu_max_ns": m.cpu_ns,
                    "cpu_recurring_ns": m.recurring_ns}),
                )
            })
            .collect::<serde_json::Map<_, _>>()
            .into()
    }
}
