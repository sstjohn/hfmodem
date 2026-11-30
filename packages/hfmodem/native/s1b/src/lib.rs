// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The S1b paced harness (S1b design §3): host pacing, bounded channels, the
//! preparation worker's actual EDF and paired meters, around S1's parser,
//! comparator, meter and model. The engine stays single-threaded; only this
//! harness owns threads. Nothing here keys a radio or opens an audio device.
#![deny(unsafe_code)]

pub mod callback;
pub mod campaign;
pub mod channel;
pub mod edf;
pub mod pace;
pub mod plan;
pub mod platform;
pub mod ready;
pub mod runner;
pub mod trace;
pub mod worker;
