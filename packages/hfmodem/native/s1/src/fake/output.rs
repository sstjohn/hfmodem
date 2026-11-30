// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::collections::VecDeque;

use hfmodem_engine::boundary::{
    ArithmeticFault, DacFlags, DacStatus, Emission, EmissionId, MonoNs, OutputFault, OutputSink,
    SampleMap, Sequence, WaveformId,
};

use crate::digest::waveform_id;

/// Armed by the script; each applies to the next emission it can affect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fault {
    Underrun { at: i64 },
    ShortWrite { frames: u32 },
    MappingLoss,
    Latency { ns: i64 },
    EndpointDeath,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EmissionLog {
    pub emission_id: EmissionId,
    /// `actual_start − sample_start`; the gate is zero.
    pub start_offset: i64,
    pub pcm: WaveformId,
    pub waveform_matches: bool,
}

/// Writes nothing: it logs placement and the PCM digest of each emission and
/// returns the DAC status a device would.
pub struct LogOutputSink {
    map: SampleMap,
    seq: Sequence,
    dead: bool,
    armed: Vec<(u32, Fault)>,
    queue: VecDeque<(MonoNs, DacStatus)>,
    log: Vec<EmissionLog>,
    seen: Vec<u32>,
}

impl LogOutputSink {
    pub fn new(map: SampleMap) -> Self {
        Self {
            map,
            seq: Sequence::default(),
            dead: false,
            armed: Vec::new(),
            queue: VecDeque::new(),
            log: Vec::new(),
            seen: Vec::new(),
        }
    }

    /// The harness hands on the capture mapping after a clock fault.
    pub fn set_map(&mut self, map: SampleMap) {
        self.map = map;
    }

    pub fn apply(&mut self, fault_id: u32, fault: Fault) {
        self.armed.push((fault_id, fault));
    }

    pub fn log(&self) -> &[EmissionLog] {
        &self.log
    }

    pub fn faults_seen(&self) -> &[u32] {
        &self.seen
    }

    fn take(&mut self, hit: impl Fn(&Fault) -> bool) -> Option<Fault> {
        let i = self.armed.iter().position(|(_, f)| hit(f))?;
        let (id, f) = self.armed.remove(i);
        self.seen.push(id);
        Some(f)
    }

    fn samples_in(&self, ns: i64) -> Result<i64, ArithmeticFault> {
        let r = self.map.rate;
        let s =
            (i128::from(ns) * i128::from(r.num())).div_euclid(i128::from(r.den()) * 1_000_000_000);
        i64::try_from(s).map_err(|_| ArithmeticFault::Overflow)
    }
}

impl OutputSink for LogOutputSink {
    fn submit(&mut self, e: &Emission<'_>) -> Result<(), OutputFault> {
        if self.dead {
            return Err(OutputFault::EndpointDead);
        }
        if e.clock != self.map.clock || e.epochs != self.map.epochs {
            return Err(OutputFault::Stale);
        }
        let start = e.sample_start;
        let end = start + e.pcm.len() as i64;
        let latency_ns = match self.take(|f| matches!(f, Fault::Latency { .. })) {
            Some(Fault::Latency { ns }) => ns,
            _ => 0,
        };
        let start_offset = self
            .samples_in(latency_ns)
            .map_err(OutputFault::Arithmetic)?;
        let pcm = waveform_id(e.pcm);
        self.log.push(EmissionLog {
            emission_id: e.emission_id,
            start_offset,
            pcm,
            waveform_matches: pcm == e.waveform,
        });
        if pcm != e.waveform {
            return Err(OutputFault::WaveformMismatch);
        }

        let mut flags = DacFlags::empty();
        let mut reached = end;
        if let Some(Fault::ShortWrite { frames }) =
            self.take(|f| matches!(f, Fault::ShortWrite { .. }))
        {
            flags |= DacFlags::SHORT_WRITE;
            reached = start + i64::from(frames).min(end - start);
        }
        if let Some(Fault::Underrun { at }) =
            self.take(|f| matches!(f, Fault::Underrun { at } if (start..end).contains(at)))
        {
            flags |= DacFlags::UNDERRUN;
            reached = reached.min(at);
        }
        let mut mapped = true;
        if self.take(|f| *f == Fault::MappingLoss).is_some() {
            flags |= DacFlags::MAPPING_LOST;
            mapped = false;
        }
        if self.take(|f| *f == Fault::EndpointDeath).is_some() {
            flags |= DacFlags::ENDPOINT_DEAD | DacFlags::TERMINAL;
            reached = start;
            mapped = false;
            self.dead = true;
        }
        let dac_ns = if mapped {
            let at = self.map.to_ns(reached).map_err(OutputFault::Arithmetic)?;
            Some(MonoNs(
                at.0.checked_add(latency_ns)
                    .ok_or(OutputFault::Arithmetic(ArithmeticFault::Overflow))?,
            ))
        } else {
            None
        };
        let status = DacStatus {
            seq: self.seq.issue().map_err(OutputFault::Arithmetic)?,
            emission_id: e.emission_id,
            clock: self.map.clock,
            epochs: self.map.epochs,
            reached_sample: reached,
            dac_ns,
            uncertainty_ns: mapped.then_some(self.map.uncertainty_ns),
            flags,
        };
        self.queue
            .push_back((dac_ns.unwrap_or(MonoNs(i64::MIN)), status));
        Ok(())
    }

    fn poll(&mut self, now: MonoNs) -> Option<DacStatus> {
        if self.queue.front()?.0 > now {
            return None;
        }
        self.queue.pop_front().map(|(_, s)| s)
    }
}
