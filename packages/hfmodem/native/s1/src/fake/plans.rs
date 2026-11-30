// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::collections::BTreeMap;

use hfmodem_engine::boundary::{
    Capsule, FixturePlans, OpportunityId, PLAN_ROWS_MAX, PlanRow, WaveformId,
};

use crate::digest::waveform_id;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlanError {
    Capacity {
        opportunity_id: OpportunityId,
        path_id: u32,
    },
    DuplicateCapsule {
        opportunity_id: OpportunityId,
        path_id: u32,
    },
    MissingCapsule {
        opportunity_id: OpportunityId,
        path_id: u32,
    },
    MissingPcm(WaveformId),
    FrameMismatch(WaveformId),
}

type Key = (OpportunityId, u32);

/// Reference-recorded rows, one default capsule per `(opportunity, path)`, and
/// the PCM they name, verified by digest. It computes no next state.
pub struct PlanBook {
    rows: BTreeMap<Key, Vec<PlanRow>>,
    capsules: BTreeMap<Key, Capsule>,
    pcm: BTreeMap<WaveformId, Vec<f32>>,
}

impl PlanBook {
    /// `rows` in reference order; `waveforms` keyed by their own digest.
    pub fn new(
        rows: impl IntoIterator<Item = PlanRow>,
        capsules: impl IntoIterator<Item = (OpportunityId, u32, Capsule)>,
        waveforms: impl IntoIterator<Item = Vec<f32>>,
    ) -> Result<Self, PlanError> {
        let pcm: BTreeMap<_, _> = waveforms
            .into_iter()
            .map(|p| (waveform_id(&p), p))
            .collect();
        let check = |w: &WaveformId, frames: u32| match pcm.get(w) {
            None => Err(PlanError::MissingPcm(*w)),
            Some(p) if p.len() != frames as usize => Err(PlanError::FrameMismatch(*w)),
            Some(_) => Ok(()),
        };
        let mut book_caps = BTreeMap::new();
        for (opportunity_id, path_id, c) in capsules {
            check(&c.waveform, c.frames)?;
            if book_caps.insert((opportunity_id, path_id), c).is_some() {
                return Err(PlanError::DuplicateCapsule {
                    opportunity_id,
                    path_id,
                });
            }
        }
        let mut book_rows: BTreeMap<Key, Vec<PlanRow>> = BTreeMap::new();
        for r in rows {
            check(&r.waveform, r.frames)?;
            let key = (r.opportunity_id, r.path_id);
            let list = book_rows.entry(key).or_default();
            if list.len() == PLAN_ROWS_MAX {
                return Err(PlanError::Capacity {
                    opportunity_id: key.0,
                    path_id: key.1,
                });
            }
            list.push(r);
        }
        if let Some(&(opportunity_id, path_id)) =
            book_rows.keys().find(|k| !book_caps.contains_key(k))
        {
            return Err(PlanError::MissingCapsule {
                opportunity_id,
                path_id,
            });
        }
        Ok(Self {
            rows: book_rows,
            capsules: book_caps,
            pcm,
        })
    }
}

impl FixturePlans for PlanBook {
    fn rows(&self, opp: &OpportunityId, path_id: u32) -> &[PlanRow] {
        self.rows.get(&(*opp, path_id)).map_or(&[], Vec::as_slice)
    }

    fn default_capsule(&self, opp: &OpportunityId, path_id: u32) -> Option<&Capsule> {
        self.capsules.get(&(*opp, path_id))
    }

    fn pcm(&self, w: &WaveformId) -> Option<&[f32]> {
        self.pcm.get(w).map(Vec::as_slice)
    }
}
