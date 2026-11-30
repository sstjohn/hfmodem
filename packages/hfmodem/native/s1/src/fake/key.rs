// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! S1's only key sink. It logs; no field can name a device.

use std::collections::VecDeque;

use hfmodem_engine::boundary::{
    ClockId, Epochs, KeyPlan, KeyRecord, KeyRecordKind, KeySink, MonoNs, RefuseReason, SampleMap,
    Sequence, Slot,
};

/// Armed by the script; each applies to the next acknowledgment or publish.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fault {
    DropAck,
    /// Held until `advance` reaches `until`.
    DelayAck {
        until: MonoNs,
    },
    /// Held until the next acknowledgment has been applied.
    ReorderAck,
    Refuse,
    /// `Pending`, then `Refused(Late)` once the lead is gone.
    Block,
}

#[derive(Clone, Copy, Debug, Default)]
struct SlotState {
    next_plan_seq: u64,
    awaiting_ack: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MapError {
    ClockChanged,
    Backward,
}

/// The generations a plan must carry to be current.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Generations {
    pub authority_gen: u64,
    pub config_gen: u64,
    pub clock: ClockId,
    pub epochs: Epochs,
}

pub struct LogKeySink {
    lead_ns: i64,
    current: Generations,
    slots: [SlotState; Slot::COUNT],
    stopped: bool,
    armed: Vec<(u32, Fault)>,
    accepted: Vec<KeyPlan>,
    blocked: Vec<KeyPlan>,
    held_acks: Vec<(Slot, u64, Option<MonoNs>)>,
    records: VecDeque<KeyRecord>,
    seq: Sequence,
    seen: Vec<u32>,
}

impl LogKeySink {
    pub fn new(lead_ns: i64, current: Generations) -> Self {
        Self {
            lead_ns,
            current,
            slots: [SlotState::default(); Slot::COUNT],
            stopped: false,
            armed: Vec::new(),
            accepted: Vec::new(),
            blocked: Vec::new(),
            held_acks: Vec::new(),
            records: VecDeque::new(),
            seq: Sequence::default(),
            seen: Vec::new(),
        }
    }

    /// The harness hands on the capture mapping after a clock fault, as it does
    /// to the output sink. Epochs only move forward on the same clock; a new
    /// epoch cancels every plan not yet logged as `Refused(Stale)` (S0 §10).
    pub fn set_map(&mut self, now: MonoNs, map: &SampleMap) -> Result<(), MapError> {
        let (old, new) = (self.current.epochs, map.epochs);
        if map.clock != self.current.clock {
            return Err(MapError::ClockChanged);
        }
        if new.loss < old.loss || new.mapping < old.mapping {
            return Err(MapError::Backward);
        }
        if new == old {
            return Ok(());
        }
        self.current.epochs = new;
        let cancelled: Vec<_> = self
            .accepted
            .drain(..)
            .chain(self.blocked.drain(..))
            .collect();
        for p in cancelled {
            self.record(p.plan_seq, now, KeyRecordKind::Refused(RefuseReason::Stale));
        }
        Ok(())
    }

    pub fn apply(&mut self, fault_id: u32, fault: Fault) {
        self.armed.push((fault_id, fault));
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

    fn record(&mut self, plan_seq: u64, at: MonoNs, kind: KeyRecordKind) {
        let seq = self.seq.issue().expect("key records fit u64");
        self.records.push_back(KeyRecord {
            seq,
            plan_seq,
            at,
            kind,
        });
    }

    fn judge(&mut self, now: MonoNs, plan: &KeyPlan) -> Result<(), RefuseReason> {
        if self.stopped {
            return Err(RefuseReason::Stopped);
        }
        let slot = &mut self.slots[plan.slot.index()];
        if plan.plan_seq != slot.next_plan_seq {
            return Err(RefuseReason::OutOfOrder);
        }
        // Past the order check a plan uses its sequence number whatever follows.
        slot.next_plan_seq += 1;
        let current = Generations {
            authority_gen: plan.authority_gen,
            config_gen: plan.config_gen,
            clock: plan.clock,
            epochs: plan.epochs,
        };
        if current != self.current {
            return Err(RefuseReason::Stale);
        }
        if slot.awaiting_ack.is_some() {
            return Err(RefuseReason::Unacknowledged);
        }
        if plan.u_ns > plan.c_ns {
            return Err(RefuseReason::Window);
        }
        if plan.k_ns.0.saturating_sub(now.0) < self.lead_ns {
            return Err(RefuseReason::Late);
        }
        if self.take(|f| *f == Fault::Refuse).is_some() {
            return Err(RefuseReason::Refused);
        }
        Ok(())
    }

    fn apply_ack(&mut self, slot: Slot, plan_seq: u64) {
        let s = &mut self.slots[slot.index()];
        if s.awaiting_ack == Some(plan_seq) {
            s.awaiting_ack = None;
        }
    }
}

impl KeySink for LogKeySink {
    fn publish(&mut self, now: MonoNs, plan: &KeyPlan) {
        match self.judge(now, plan) {
            Err(reason) => self.record(plan.plan_seq, now, KeyRecordKind::Refused(reason)),
            Ok(()) if self.take(|f| *f == Fault::Block).is_some() => {
                self.blocked.push(*plan);
                self.record(plan.plan_seq, now, KeyRecordKind::Pending);
            }
            Ok(()) => {
                self.slots[plan.slot.index()].awaiting_ack = Some(plan.plan_seq);
                self.accepted.push(*plan);
                self.record(plan.plan_seq, now, KeyRecordKind::Accepted);
            }
        }
    }

    fn advance(&mut self, now: MonoNs) {
        let lead = self.lead_ns;
        let (late, blocked): (Vec<_>, Vec<_>) = self
            .blocked
            .drain(..)
            .partition(|p| p.k_ns.0.saturating_sub(now.0) < lead);
        self.blocked = blocked;
        for p in late {
            self.record(p.plan_seq, now, KeyRecordKind::Refused(RefuseReason::Late));
        }
        let (due, ack_later): (Vec<_>, Vec<_>) = self
            .held_acks
            .drain(..)
            .partition(|&(_, _, until)| until.is_some_and(|u| u <= now));
        self.held_acks = ack_later;
        for (slot, plan_seq, _) in due {
            self.apply_ack(slot, plan_seq);
        }
        let (keyed, waiting): (Vec<_>, Vec<_>) =
            self.accepted.drain(..).partition(|p| p.k_ns <= now);
        self.accepted = waiting;
        for p in keyed {
            self.record(
                p.plan_seq,
                now,
                KeyRecordKind::Logged {
                    k: p.k_ns,
                    u: p.u_ns,
                    c: p.c_ns,
                },
            );
        }
    }

    fn ack(&mut self, slot: Slot, plan_seq: u64) -> Result<(), RefuseReason> {
        if self.slots[slot.index()].awaiting_ack != Some(plan_seq) {
            return Err(RefuseReason::OutOfOrder);
        }
        match self.take(|f| {
            matches!(
                f,
                Fault::DropAck | Fault::DelayAck { .. } | Fault::ReorderAck
            )
        }) {
            Some(Fault::DropAck) => {}
            Some(Fault::DelayAck { until }) => self.held_acks.push((slot, plan_seq, Some(until))),
            Some(Fault::ReorderAck) => self.held_acks.push((slot, plan_seq, None)),
            _ => {
                self.apply_ack(slot, plan_seq);
                let (reordered, rest): (Vec<_>, Vec<_>) =
                    self.held_acks.drain(..).partition(|h| h.2.is_none());
                self.held_acks = rest;
                for (s, p, _) in reordered {
                    self.apply_ack(s, p);
                }
            }
        }
        Ok(())
    }

    /// Latches; every accepted or blocked plan not yet logged is cancelled.
    fn stop(&mut self, now: MonoNs) {
        self.stopped = true;
        let cancelled: Vec<_> = self
            .accepted
            .drain(..)
            .chain(self.blocked.drain(..))
            .collect();
        for p in cancelled {
            self.record(p.plan_seq, now, KeyRecordKind::Stopped);
        }
    }

    fn drain(&mut self, out: &mut [KeyRecord]) -> usize {
        let n = out.len().min(self.records.len());
        for (slot, r) in out.iter_mut().zip(self.records.drain(..n)) {
            *slot = r;
        }
        n
    }
}
