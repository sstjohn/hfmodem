// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! S1 fakes, fixtures, the comparator and the S1a harness (S1 design §3–§5).
//! Nothing here keys a radio or opens an audio device.
#![deny(unsafe_code)]

pub mod bounds;
pub mod compare;
pub mod digest;
pub mod fake;
pub mod fixture;
pub mod harness;
pub mod meter;
pub mod model;
pub mod outputs;
pub mod provenance;
pub mod sites;
pub mod units;
