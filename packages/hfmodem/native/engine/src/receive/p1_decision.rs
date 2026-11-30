// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use arrayvec::ArrayVec;

use super::p1_memory::{self, Addition, Memory, Softs};
use super::p1_packet::{self, Packet};
use super::p1_tones::{Arithmetic, MarkSpace, StreamPair};

/// An expected-packet read against packet memory: the ordinary decode, or
/// the softs it adds to memory and any combined decode. `state` is memory
/// after the read; nothing changes until a caller commits it.
#[cfg_attr(test, derive(PartialEq))]
pub struct Proposal {
    pub state: Memory,
    /// One for each baud tried, 100 then 200.
    pub softs: ArrayVec<Softs, 2>,
    pub additions: ArrayVec<Addition, 2>,
    pub ordinary: Option<Packet>,
}

pub fn expected(
    state: &Memory,
    samples: &[f32],
    arithmetic: Arithmetic,
) -> Result<Proposal, &'static str> {
    super::work::complete(expected_work(
        state,
        samples,
        &mut MarkSpace::request(arithmetic),
    ))
}

pub async fn expected_work(
    state: &Memory,
    samples: &[f32],
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> Result<Proposal, &'static str> {
    let mut out = Proposal {
        state: state.clone(),
        softs: ArrayVec::new(),
        additions: ArrayVec::new(),
        ordinary: p1_packet::expected_work(samples, marks).await?,
    };
    if out.ordinary.is_some() {
        out.state.clear();
        return Ok(out);
    }
    for baud in [100, 200] {
        let softs = p1_memory::packet_softs_work(samples, baud, marks).await?;
        if !softs.values.is_empty() {
            out.additions
                .push(out.state.add(softs.values.clone(), baud)?);
        }
        out.softs.push(softs);
        super::work::checkpoint().await;
        if out.additions.last().is_some_and(|a| a.selected.is_some()) {
            break;
        }
    }
    Ok(out)
}
