// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Scripted fakes for the S1 boundary (design §3.1–§3.6). Faults come only from
//! a fixture's script; each fake records the `fault_id` of every fault when it
//! takes effect.

pub mod capture;
pub mod clock;
pub mod key;
pub mod output;
pub mod plans;

/// A scripted fault, by the interface it targets.
#[derive(Clone, Debug, PartialEq)]
pub enum Fault {
    Clock(clock::Fault),
    Capture(capture::Fault),
    Output(output::Fault),
    Key(key::Fault),
}
