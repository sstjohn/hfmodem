// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

pub const SCALAR: &str = "p1-f32-scalar-h64-v1";
pub const NEON: &str = "p1-f32-neon-h64-v1";

pub const PLAIN: &str = "p1-f32-scalar-h64-single-plan-v1";

pub const LIVE: &str = "p1-f32-scalar-h64-ct-bluestein-v1";

// `PreparedRx` identities (S1 design §7.3): N4026's arithmetic, and the
// stream-origin mark/space bank with every other bank as N4026.
pub const V2_SCALAR: &str = "p1-f32-scalar-h64-v2";
pub const V2_NEON: &str = "p1-f32-neon-h64-v2";
pub const STREAM_SCALAR: &str = "p1-f32-scalar-h64-stream-v1";
pub const STREAM_NEON: &str = "p1-f32-neon-h64-stream-v1";

pub fn validate(id: &str) -> Result<(), &'static str> {
    match id {
        SCALAR | NEON | PLAIN | LIVE => Ok(()),
        _ => Err("unknown or reserved arithmetic identity"),
    }
}
