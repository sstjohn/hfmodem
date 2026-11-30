// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The campaign file (S1b schemas §4.3), as far as B7's runner needs it: the
//! episode order, each episode's session and horizon, and the identities
//! that bind them. The frozen counts and long-campaign comparison are B11's.
use hfmodem_engine::boundary::Digest;
use hfmodem_s1::{
    digest::{from_hex, sha256, to_hex},
    fixture,
};
use serde_json::Value;

pub type Result<T> = std::result::Result<T, String>;

pub const SESSION_DERIVATION: &str = "sha256-s1b-session-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// A short campaign: semantics and pacing, an incomplete count gate.
    Smoke,
    Full,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Episode {
    pub ordinal: u32,
    pub fixture_id: Digest,
    pub session_id: u128,
    pub initial_connect_gen: u32,
    pub horizon_sample: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Campaign {
    pub id: Digest,
    pub seed: Digest,
    pub unit_policy_id: String,
    pub coverage: Coverage,
    pub order: Vec<Episode>,
}

/// The first 16 bytes of SHA-256 of the tag, seed and ordinal, little-endian.
pub fn session_id(seed: &Digest, ordinal: u32) -> u128 {
    let mut bytes = b"s1b-session-v1".to_vec();
    bytes.extend_from_slice(&seed.0);
    bytes.extend_from_slice(&ordinal.to_le_bytes());
    u128::from_le_bytes(sha256(&bytes).0[..16].try_into().unwrap())
}

/// The campaign's ID: its canonical content with the ID omitted.
pub fn id_of(v: &Value) -> Result<Digest> {
    let mut body = v.clone();
    body.as_object_mut()
        .ok_or("campaign is not an object")?
        .remove("campaign_id");
    let text = fixture::canonical(&body).map_err(|e| format!("campaign: {e:?}"))?;
    Ok(sha256(text.as_bytes()))
}

pub fn read(bytes: &[u8]) -> Result<Campaign> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("campaign: {e}"))?;
    let bad = |k: &str| format!("campaign.{k}");
    let digest = |v: &Value, k: &str| v[k].as_str().and_then(from_hex).ok_or_else(|| bad(k));
    if v["schema_version"] != 2 {
        return Err(bad("schema_version"));
    }
    if v["accelerated"] != false {
        return Err("a timed S1b campaign is never accelerated".into());
    }
    if v["session_derivation"] != SESSION_DERIVATION {
        return Err(bad("session_derivation"));
    }
    let id = digest(&v, "campaign_id")?;
    if id != id_of(&v)? {
        return Err(format!(
            "campaign_id {} is not its content's {}",
            to_hex(&id),
            to_hex(&id_of(&v)?)
        ));
    }
    let seed = digest(&v, "seed")?;
    let coverage = match v["coverage"].as_str() {
        Some("smoke") => Coverage::Smoke,
        Some("full") => Coverage::Full,
        _ => return Err(bad("coverage")),
    };
    let mut order = Vec::new();
    for (i, e) in v["order"]
        .as_array()
        .ok_or_else(|| bad("order"))?
        .iter()
        .enumerate()
    {
        let at = |k: &str| format!("campaign.order[{i}].{k}");
        let ordinal = e["ordinal"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| at("ordinal"))?;
        let session_id: u128 = e["session_id"]
            .as_str()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| at("session_id"))?;
        if session_id != self::session_id(&seed, ordinal) {
            return Err(format!("{}: not the derived session", at("session_id")));
        }
        if order.iter().any(|x: &Episode| x.session_id == session_id) {
            return Err(format!("{}: a session collision", at("session_id")));
        }
        if e["tape_start"] != 0 {
            return Err(format!(
                "{}: an episode starts at sample zero",
                at("tape_start")
            ));
        }
        if e["recording"] != false {
            return Err(format!("{}: the recording tap is B9's", at("recording")));
        }
        order.push(Episode {
            ordinal,
            fixture_id: digest(e, "fixture_id").map_err(|_| at("fixture_id"))?,
            session_id,
            initial_connect_gen: e["initial_connect_gen"]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| at("initial_connect_gen"))?,
            horizon_sample: e["horizon_sample"]
                .as_i64()
                .ok_or_else(|| at("horizon_sample"))?,
        });
    }
    if order.is_empty() {
        return Err(bad("order"));
    }
    Ok(Campaign {
        id,
        seed,
        unit_policy_id: v["unit_policy_id"]
            .as_str()
            .ok_or_else(|| bad("unit_policy_id"))?
            .into(),
        coverage,
        order,
    })
}
