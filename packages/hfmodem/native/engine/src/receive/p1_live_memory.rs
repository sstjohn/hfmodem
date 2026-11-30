// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

pub(super) const REFUSAL: &str = "live read exceeds memory ceiling";

pub(super) fn trace_limit(count: usize, limit: usize) -> Result<(), &'static str> {
    if super::work::is_bounded() && count > limit {
        Err(REFUSAL)
    } else {
        Ok(())
    }
}
