// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
#![deny(unsafe_code)]

mod grid_fold;

pub use grid_fold::fold_grid;

pub mod boundary;
pub mod fec;
pub mod polar;
pub mod frontend;
pub mod p1;
pub mod receive;

pub mod p3;
