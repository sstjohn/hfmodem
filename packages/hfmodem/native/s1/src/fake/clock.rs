// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use hfmodem_engine::boundary::{
    ArithmeticFault, ClockId, HostClock, MonoNs, Rational, SampleClock, SampleMap, SampleRange,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fault {
    /// A new mapping epoch whose rate is the nominal rate off by `ppm`.
    Drift {
        ppm: Rational,
    },
    /// The next capture stamp lands `ns` late, in the future of its delivery.
    FutureStamp {
        ns: i64,
    },
    Uncertainty {
        ns: u32,
    },
    EpochChange,
    /// Host time jumps `host_ns` while the sample stream stands still.
    Suspend {
        host_ns: i64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClockError {
    Backward { now: MonoNs, to: MonoNs },
    NegativeSuspend,
    Arithmetic(ArithmeticFault),
}

impl From<ArithmeticFault> for ClockError {
    fn from(f: ArithmeticFault) -> Self {
        Self::Arithmetic(f)
    }
}

/// The sample-to-ns mapping and the host clock, advanced independently and
/// only by script.
#[derive(Clone, Debug)]
pub struct FakeClocks {
    map: SampleMap,
    nominal: Rational,
    host_clock: ClockId,
    host_now: MonoNs,
    future_stamps: Vec<(u32, i64)>,
    seen: Vec<u32>,
}

impl FakeClocks {
    pub fn new(map: SampleMap, host_clock: ClockId, host_start: MonoNs) -> Self {
        Self {
            nominal: map.rate,
            map,
            host_clock,
            host_now: host_start,
            future_stamps: Vec::new(),
            seen: Vec::new(),
        }
    }

    /// A script `host_ns` line: host time never decreases.
    pub fn set_host(&mut self, to: MonoNs) -> Result<(), ClockError> {
        if to < self.host_now {
            return Err(ClockError::Backward {
                now: self.host_now,
                to,
            });
        }
        self.host_now = to;
        Ok(())
    }

    /// A refused fault leaves both clocks as they were.
    pub fn apply(
        &mut self,
        fault_id: u32,
        at_sample: i64,
        fault: &Fault,
    ) -> Result<(), ClockError> {
        match *fault {
            Fault::Drift { ppm } => {
                self.map = self.remapped(at_sample, 0, drifted(self.nominal, ppm)?)?
            }
            Fault::FutureStamp { ns } => {
                self.future_stamps.push((fault_id, ns));
                return Ok(());
            }
            Fault::Uncertainty { ns } => self.map.uncertainty_ns = ns,
            Fault::EpochChange => self.map = self.remapped(at_sample, 0, self.map.rate)?,
            Fault::Suspend { host_ns } => {
                if host_ns < 0 {
                    return Err(ClockError::NegativeSuspend);
                }
                let to = self
                    .host_now
                    .0
                    .checked_add(host_ns)
                    .ok_or(ArithmeticFault::Overflow)?;
                self.map = self.remapped(at_sample, host_ns, self.map.rate)?;
                self.host_now = MonoNs(to);
            }
        }
        self.seen.push(fault_id);
        Ok(())
    }

    /// Continuous at `at_sample` (plus `jump_ns`), refusing every earlier sample.
    fn remapped(
        &self,
        at_sample: i64,
        jump_ns: i64,
        rate: Rational,
    ) -> Result<SampleMap, ArithmeticFault> {
        let mut m = self.map;
        let origin = m.to_ns(at_sample)?;
        m.origin_ns = MonoNs(
            origin
                .0
                .checked_add(jump_ns)
                .ok_or(ArithmeticFault::Overflow)?,
        );
        m.origin_sample = at_sample;
        m.rate = rate;
        m.rate_interval = SampleRange::new(at_sample, m.rate_interval.end().max(at_sample))
            .map_err(|_| ArithmeticFault::OutsideMap)?;
        m.valid =
            SampleRange::new(at_sample, m.valid.end()).map_err(|_| ArithmeticFault::OutsideMap)?;
        m.epochs.mapping = m
            .epochs
            .mapping
            .checked_add(1)
            .ok_or(ArithmeticFault::Overflow)?;
        Ok(m)
    }

    pub(crate) fn open_loss_epoch(&mut self) -> Result<(), ArithmeticFault> {
        let e = &mut self.map.epochs;
        e.loss = e.loss.checked_add(1).ok_or(ArithmeticFault::Overflow)?;
        Ok(())
    }

    /// Armed future stamps add up on the next block.
    pub(crate) fn peek_future_stamp(&self) -> Result<i64, ArithmeticFault> {
        self.future_stamps
            .iter()
            .try_fold(0i64, |sum, &(_, ns)| sum.checked_add(ns))
            .ok_or(ArithmeticFault::Overflow)
    }

    pub(crate) fn take_future_stamp(&mut self) {
        self.seen
            .extend(self.future_stamps.drain(..).map(|(id, _)| id));
    }

    pub fn faults_seen(&self) -> &[u32] {
        &self.seen
    }
}

fn drifted(nominal: Rational, ppm: Rational) -> Result<Rational, ArithmeticFault> {
    let q = i128::from(ppm.den());
    let num = i128::from(nominal.num()) * (1_000_000 * q + i128::from(ppm.num()));
    let den = i128::from(nominal.den()) * 1_000_000 * q;
    let g = gcd(num.unsigned_abs(), den.unsigned_abs()) as i128;
    let (num, den) = (num / g, den / g);
    Rational::new(
        i64::try_from(num).map_err(|_| ArithmeticFault::Overflow)?,
        u32::try_from(den).map_err(|_| ArithmeticFault::Overflow)?,
    )
    .map_err(|_| ArithmeticFault::Overflow)
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

impl SampleClock for FakeClocks {
    fn map(&self) -> &SampleMap {
        &self.map
    }
}

impl HostClock for FakeClocks {
    fn clock(&self) -> ClockId {
        self.host_clock
    }

    fn now(&mut self) -> MonoNs {
        self.host_now
    }
}
