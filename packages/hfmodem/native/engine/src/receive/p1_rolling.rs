// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use super::p1_packet::{self, Packet};
use super::p1_tones::{Arithmetic, MarkSpace, StreamPair};
use super::work::{Lease, lease, leased};
use super::{p1_hann::HannBank, p1_profile as profile, p2_markers as markers};
use std::time::Instant;

pub type CS = (usize, usize, i32);
pub type Connect = (String, String, bool, f64, usize);
pub type Frames = Vec<(f64, Connect)>;
/// Frames a decoder returns inside a read.
type Found = Lease<(f64, Connect)>;

fn ns(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}
#[cfg_attr(test, derive(PartialEq))]
pub enum Observation {
    Control(f64, CS, bool),
    Connect(f64, Connect, &'static str),
    Packet(usize, Packet),
    Presence(f64, Option<[f64; 3]>),
}
#[derive(Clone)]
#[cfg_attr(test, derive(PartialEq))]
pub struct Request {
    pub kind: &'static str,
    pub start: usize,
    pub end: usize,
    pub t0: f64,
    pub dur: f64,
    pub centre: Option<f64>,
}

enum Phase {
    Search,
    Markers,
    Hop,
    Controls,
    CallCentres,
    CallFrames,
    Packets,
    Presence,
    Next,
    Done,
    Fault,
}
pub struct RxP1Rolling {
    audio: Lease<f32>,
    arithmetic: Arithmetic,
    bank: HannBank,
    hop: usize,
    hi: usize,
    stage: Phase,
    burst: usize,
    bursts: Lease<(f64, f64)>,
    acquiring: bool,
    controls: bool,
    linked: bool,
    mycall: Option<String>,
    strict: bool,
    last_cs: f64,
    last_spare: f64,
    last_fsk: f64,
    last_dec: f64,
    last_callb: f64,
    in_session: bool,
    present: bool,
    veto: bool,
    saved: Option<CS>,
    centres: Lease<f64>,
    centre: usize,
    callb: Found,
    pending: Option<Request>,
    requests: Lease<Request>,
    observations: Lease<Observation>,
    marker: Lease<markers::Marker>,
    times: [u64; 5],
    limit: usize,
    cs_max_errors: usize,
    acquire_hop: f64,
    acquire_span: f64,
}

impl RxP1Rolling {
    pub fn live_record_bytes() -> usize {
        8192 * size_of::<Request>()
            + 1024 * (size_of::<Observation>() + size_of::<(f64, Connect)>() + 128)
            + 4096 * size_of::<markers::Marker>()
    }

    pub fn live_config(&mut self, cs_max_errors: usize, hop: f64, span: f64) {
        self.cs_max_errors = cs_max_errors;
        self.acquire_hop = hop;
        self.acquire_span = span;
    }

    pub async fn new_work(
        audio: &[f32],
        arithmetic: &str,
        hop_s: f64,
        acquiring: bool,
        p1_controls: bool,
        linked: bool,
        mycall: Option<String>,
        strict: bool,
        observation_limit: usize,
    ) -> Result<Self, &'static str> {
        if !hop_s.is_finite()
            || hop_s * 48000.0 < 1.0
            || hop_s > 16.0
            || observation_limit == 0
            || observation_limit > 8192
            || mycall.as_ref().is_some_and(|s| s.len() > 32)
        {
            return Err("invalid rolling limits");
        }
        let mut bank = HannBank::new_work(0, audio.len(), 0).await?;
        bank.push_work(0, audio).await?;
        let mut samples = lease(audio.len());
        for chunk in audio.chunks(1024) {
            samples.extend_from_slice(chunk);
            super::work::checkpoint().await;
        }
        Ok(Self {
            audio: samples,
            arithmetic: Arithmetic::from_id(arithmetic)?,
            bank,
            hop: (hop_s * 48000.0) as usize,
            hi: 0,
            stage: Phase::Search,
            burst: 0,
            bursts: Lease::default(),
            acquiring,
            controls: p1_controls,
            linked,
            mycall,
            strict,
            last_cs: -1e9,
            last_spare: -1e9,
            last_fsk: -1e9,
            last_dec: -1e9,
            last_callb: -1e9,
            in_session: false,
            present: false,
            veto: false,
            saved: None,
            centres: Lease::default(),
            centre: 0,
            callb: lease(observation_limit),
            pending: None,
            requests: lease(8192),
            observations: lease(observation_limit),
            marker: Lease::default(),
            times: [0; 5],
            limit: observation_limit,
            cs_max_errors: 0,
            acquire_hop: 0.00125,
            acquire_span: 0.139,
        })
    }

    pub fn complete(&mut self, robust: &[u8], normal: &[u8]) -> Result<(), &'static str> {
        let mut marks = MarkSpace::request(self.arithmetic);
        super::work::complete(self.complete_work(robust, normal, &mut marks))
    }

    /// Runs every request of the read; `marks` holds the 1400/1600 Hz bank
    /// for the control, connect, packet and presence reads.
    pub async fn complete_work(
        &mut self,
        robust: &[u8],
        normal: &[u8],
        marks: &mut MarkSpace<'_, impl StreamPair>,
    ) -> Result<(), &'static str> {
        let (mut cs, mut frames) = (None, None);
        while let Some(req) = self.step_work(cs.take(), frames.take(), marks).await? {
            let audio = &self.audio[req.start..req.end];
            match req.kind {
                "control" => {
                    let grid = super::p1_grid::read_work(
                        audio,
                        &[req.t0],
                        &super::p1_grid::Config {
                            baud: 100,
                            duration: req.dur,
                            frequencies: super::p1_connect::fixed_pair(),
                            threshold: 0.0,
                            msb_first: false,
                            stop_first: true,
                        },
                        &mut marks.at(req.start),
                    )
                    .await?;
                    cs = grid
                        .trials
                        .first()
                        .and_then(|t| t.cs)
                        .map(|(c, e, s)| (c, e as usize, s as i32));
                }
                "acquire" => {
                    let (support, valid) = super::p1_acquire::acquire_support(
                        audio.len(),
                        req.t0,
                        req.dur,
                        self.acquire_span,
                    )?;
                    let x = if valid {
                        super::work::collect(
                            audio[support.0 as usize..support.1 as usize]
                                .iter()
                                .map(|&x| x as f64),
                        )
                        .await
                    } else {
                        Default::default()
                    };
                    cs = super::p1_acquire::acquire_work(
                        &mut super::spectral::FftCache,
                        valid.then_some(x.as_slice()),
                        support,
                        self.acquire_span,
                        self.acquire_hop,
                    )
                    .await?
                    .result
                    .map(|(c, _, s)| (c, 0, s as i32));
                }
                "connect" => {
                    frames = Some(leased(
                        super::p1_connect::decode_work(audio, None, &mut marks.at(req.start))
                            .await?
                            .result
                            .map(|c| (0.0, c)),
                    ));
                }
                "callb" => {
                    let centre = req.centre.ok_or("missing call-B centre")?;
                    let pairs = [[
                        super::coordinates::Frequency::new((centre - 100.0) as i64, 1)?,
                        super::coordinates::Frequency::new((centre + 100.0) as i64, 1)?,
                    ]];
                    frames = Some(leased(
                        super::p1_connect::scan_work(audio, None, &pairs, self.arithmetic)
                            .await?
                            .hits
                            .drain(..)
                            .map(|(start, c, _, _)| (start as f64 / 48000.0, c)),
                    ));
                }
                "search_calls" => {
                    frames = Some(leased(
                        super::p1_call_scan::search_work(
                            audio,
                            self.mycall.as_ref().ok_or("missing called station")?,
                            robust,
                            normal,
                            self.strict,
                            self.arithmetic,
                        )
                        .await?
                        .result
                        .drain(..)
                        .map(|(end, c)| (end as f64 / 48000.0, c)),
                    ));
                }
                _ => return Err("unknown live rolling request"),
            }
        }
        Ok(())
    }

    fn emit(&mut self, o: Observation) -> Result<(), &'static str> {
        if self.observations.len() == self.limit {
            return Err("rolling observation limit exceeded");
        }
        self.observations.push(o);
        Ok(())
    }
    fn control(&mut self, cs: Option<CS>) -> Result<(), &'static str> {
        if let Some(cs) = cs {
            let t = (self.hi as f64 + self.bursts[self.burst].0 * 48000.0) / 48000.0;
            if cs.1 == 0 {
                let last = if cs.0 >= 4 {
                    &mut self.last_spare
                } else {
                    &mut self.last_cs
                };
                if t - *last > 0.3 {
                    *last = t;
                    self.emit(Observation::Control(t, cs, false))?;
                }
            }
        }
        self.burst += 1;
        self.stage = Phase::Controls;
        Ok(())
    }
    fn request(
        &mut self,
        kind: &'static str,
        centre: Option<f64>,
    ) -> Result<Option<Request>, &'static str> {
        if self.requests.len() == 8192 {
            return Err("rolling request limit exceeded");
        }
        let (t0, dur) = if matches!(kind, "control" | "acquire") {
            self.bursts[self.burst]
        } else {
            (0.0, 0.0)
        };
        let r = Request {
            kind,
            start: self.hi,
            end: if kind == "search_calls" {
                self.audio.len()
            } else {
                (self.hi + 96000).min(self.audio.len())
            },
            t0,
            dur,
            centre,
        };
        self.requests.push(r.clone());
        self.pending = Some(r.clone());
        Ok(Some(r))
    }
    fn step(
        &mut self,
        cs: Option<CS>,
        frames: Option<Frames>,
    ) -> Result<Option<Request>, &'static str> {
        let mut marks = MarkSpace::request(self.arithmetic);
        super::work::complete(self.step_work(cs, frames.map(Lease::from), &mut marks))
    }

    async fn step_work(
        &mut self,
        cs: Option<CS>,
        frames: Option<Found>,
        marks: &mut MarkSpace<'_, impl StreamPair>,
    ) -> Result<Option<Request>, &'static str> {
        let begin = Instant::now();
        let answer = self.run_work(cs, frames, marks).await;
        self.times[4] += ns(begin);
        if answer.is_err() {
            self.stage = Phase::Fault;
            self.pending = None;
        }
        answer
    }
    async fn run_work(
        &mut self,
        cs: Option<CS>,
        frames: Option<Found>,
        marks: &mut MarkSpace<'_, impl StreamPair>,
    ) -> Result<Option<Request>, &'static str> {
        if let Some(req) = self.pending.take() {
            let mut frames = frames.unwrap_or_default();
            match req.kind {
                "search_calls" => {
                    for (t, c) in frames.drain(..) {
                        self.emit(Observation::Connect(t, c, "search"))?;
                    }
                }
                "control" => {
                    if self.acquiring && (cs.is_none() || cs.unwrap().1 != 0 || cs.unwrap().0 >= 4)
                    {
                        self.saved = cs;
                        return self.request("acquire", None);
                    }
                    self.control(cs)?;
                }
                "acquire" => {
                    let t = (self.hi as f64 + self.bursts[self.burst].0 * 48000.0) / 48000.0;
                    if let Some(c) = cs.filter(|_| t - self.last_cs > 0.3) {
                        self.last_cs = t;
                        self.emit(Observation::Control(t, c, true))?;
                        self.burst += 1;
                        self.stage = Phase::Controls;
                    } else {
                        let saved = self.saved.take();
                        self.control(saved)?;
                    }
                }
                "connect" => {
                    if frames.len() > 1 {
                        return Err("connect returns at most one record");
                    }
                    if let Some((_, c)) = frames.pop() {
                        let t = self.hi as f64 / 48000.0;
                        self.last_fsk = t;
                        self.last_dec = t;
                        self.in_session = true;
                        self.emit(Observation::Connect(t, c, "connect"))?;
                        self.stage = Phase::Next;
                    }
                }
                "callb" => {
                    for (t, c) in frames.drain(..) {
                        if self.in_session
                            || self.linked
                            || self.callb.iter().all(|(was, _)| (t - was).abs() >= 0.88)
                        {
                            if self.callb.len() == self.limit {
                                return Err("call-B record limit exceeded");
                            }
                            self.callb.push((t, c));
                        }
                    }
                    self.centre += 1;
                }
                _ => return Err("unknown decoder seam"),
            }
        }
        loop {
            super::work::checkpoint().await;
            let end = (self.hi + 96000).min(self.audio.len());
            let at = self.hi as f64 / 48000.0;
            match self.stage {
                Phase::Search => {
                    self.stage = Phase::Markers;
                    if self.mycall.as_ref().is_some_and(|s| !s.is_empty()) {
                        return self.request("search_calls", None);
                    }
                }
                Phase::Markers => {
                    let t = Instant::now();
                    self.marker = markers::find_markers_work(&self.audio, 0.90).await?;
                    self.times[2] += ns(t);
                    self.stage = Phase::Hop;
                }
                Phase::Hop => {
                    if self.hi >= self.audio.len() {
                        self.stage = Phase::Done;
                        continue;
                    }
                    let t = Instant::now();
                    let sp = profile::Spectrum::new_work(&self.audio[self.hi..end], true).await;
                    self.veto = markers::veto(&self.marker, at, end as f64 / 48000.0);
                    self.present = !self.veto && sp.fsk_work().await.0;
                    drop(sp);
                    super::work::checkpoint().await;
                    self.times[1] += ns(t);
                    let t = Instant::now();
                    self.bursts = if self.controls {
                        let p = self
                            .bank
                            .profile_work(self.hi as i64, end - self.hi, false)
                            .await?;
                        let bursts = profile::cs_length(
                            &profile::runs_work(&p.p1, &p.wide, &p.centres).await,
                        );
                        drop(p);
                        super::work::checkpoint().await;
                        bursts
                    } else {
                        Lease::default()
                    };
                    self.times[0] += ns(t);
                    self.burst = 0;
                    self.stage = Phase::Controls;
                }
                Phase::Controls => {
                    if self.burst < self.bursts.len() {
                        return self.request("control", None);
                    }
                    self.stage = Phase::CallCentres;
                    if self.present && at - self.last_fsk > 0.5 {
                        return self.request("connect", None);
                    }
                }
                Phase::CallCentres => {
                    self.callb.clear();
                    self.centre = 0;
                    let t = Instant::now();
                    self.centres = if self.veto {
                        Lease::default()
                    } else if self.in_session || self.linked {
                        leased([1500.0])
                    } else {
                        profile::Spectrum::new_work(&self.audio[self.hi..end], false)
                            .await
                            .centres()
                            .0
                    };
                    super::work::checkpoint().await;
                    self.times[1] += ns(t);
                    self.stage = Phase::CallFrames;
                }
                Phase::CallFrames => {
                    if self.centre < self.centres.len() {
                        return self.request("callb", Some(self.centres[self.centre]));
                    }
                    if !self.in_session && !self.linked {
                        super::work::sort(&mut self.callb, |a, b| a.0.total_cmp(&b.0)).await;
                    }
                    let mut fresh =
                        super::work::filter_collect(self.callb.iter().cloned(), |(t, _)| {
                            at + t - self.last_callb > 0.88
                        })
                        .await;
                    if let Some((t, _)) = fresh.last() {
                        self.last_fsk = at + t;
                        self.last_callb = at + t;
                        for (t, c) in fresh.drain(..) {
                            self.emit(Observation::Connect(at + t, c, "callb"))?;
                        }
                        self.stage = Phase::Next;
                    } else {
                        self.stage = Phase::Packets;
                    }
                }
                Phase::Packets => {
                    self.stage = Phase::Presence;
                    if self.in_session && at - self.last_dec > 0.5 {
                        let t = Instant::now();
                        let rows = super::trials::len();
                        let mut packets = p1_packet::rolling_work(
                            &self.audio[self.hi..end],
                            &mut marks.at(self.hi),
                            self.limit,
                        )
                        .await?;
                        super::trials::offset(rows, self.hi as i64).await;
                        super::work::checkpoint().await;
                        self.times[3] += ns(t);
                        if !packets.is_empty() {
                            self.last_fsk = at;
                            self.last_dec = at;
                            for p in packets.drain(..) {
                                self.emit(Observation::Packet(self.hi + p.start, p))?;
                            }
                            self.stage = Phase::Next;
                        }
                    }
                }
                Phase::Presence => {
                    self.stage = Phase::Next;
                    if self.present && at - self.last_fsk > 0.5 {
                        self.emit(Observation::Presence(at, None))?;
                        continue;
                    }
                    if !self.veto {
                        let t = Instant::now();
                        let reply =
                            profile::reply_work(&self.audio[self.hi..end], &mut marks.at(self.hi))
                                .await?;
                        self.times[1] += ns(t);
                        if let Some(r) = reply.filter(|_| at - self.last_fsk > 0.5) {
                            self.last_fsk = at;
                            self.emit(Observation::Presence(at, Some(r)))?;
                        }
                    }
                }
                Phase::Next => {
                    self.hi += self.hop;
                    self.stage = Phase::Hop;
                }
                Phase::Done => return Ok(None),
                Phase::Fault => return Err("faulted rolling read"),
            }
        }
    }
    #[cfg(test)]
    pub fn live_test_counts(&self) -> [usize; 3] {
        [
            self.observations
                .iter()
                .filter(|o| matches!(o, Observation::Connect(..)))
                .count(),
            self.marker.len(),
            self.observations
                .iter()
                .filter(|o| matches!(o, Observation::Packet(..)))
                .count(),
        ]
    }
}
#[cfg(test)]
impl RxP1Rolling {
    pub fn assert_identical(&self, other: &Self) {
        assert!(self.observations == other.observations);
        assert!(self.requests == other.requests);
        assert!(self.marker == other.marker);
        let bits = |rx: &Self| {
            let mut out = Vec::new();
            for observation in &rx.observations {
                match observation {
                    Observation::Control(t, _, _) => out.push(t.to_bits()),
                    Observation::Connect(t, c, _) => out.extend([t.to_bits(), c.3.to_bits()]),
                    Observation::Packet(_, _) => (),
                    Observation::Presence(t, reply) => {
                        out.push(t.to_bits());
                        out.extend(reply.iter().flatten().map(|x| x.to_bits()));
                    }
                }
            }
            for request in &rx.requests {
                out.extend([request.t0.to_bits(), request.dur.to_bits()]);
                out.extend(request.centre.map(f64::to_bits));
            }
            for marker in &rx.marker {
                out.extend([marker.0.to_bits(), marker.4.to_bits()]);
            }
            out
        };
        assert_eq!(bits(self), bits(other));
    }
}

impl RxP1Rolling {
    pub fn advance(
        &mut self,
        cs: Option<CS>,
        frames: Option<Frames>,
    ) -> Result<Option<Request>, &'static str> {
        if self.pending.is_none() && (cs.is_some() || frames.is_some()) {
            return Err("unsolicited decoder result");
        }
        if let Some(req) = &self.pending {
            if (matches!(req.kind, "control" | "acquire") && frames.is_some())
                || (!matches!(req.kind, "control" | "acquire") && cs.is_some())
            {
                return Err("wrong decoder result kind");
            }
        }
        if cs.is_some_and(|c| c.0 > 5 || !(0..=1).contains(&c.2))
            || frames.as_ref().is_some_and(|f| {
                f.len() > self.limit
                    || f.iter().any(|(t, c)| {
                        !t.is_finite() || !c.3.is_finite() || c.0.len() > 32 || c.1.len() > 32
                    })
            })
        {
            return Err("invalid supplied decoder records");
        }
        self.step(cs, frames)
    }
}

pub fn profile(
    audio: &[f32],
    arithmetic: &str,
) -> Result<
    (
        super::p1_hann::Profile,
        Vec<(f64, f64)>,
        (bool, [f64; 2]),
        (Vec<f64>, Vec<f64>),
        Option<[f64; 3]>,
        Vec<[f64; 2]>,
    ),
    &'static str,
> {
    let mut bank = HannBank::new(0, audio.len(), 0)?;
    bank.push(0, audio)?;
    let p = bank.profile(0, audio.len(), false)?;
    let runs = profile::runs(&p.p1, &p.wide, &p.centres);
    let fsk = profile::Spectrum::new(audio, true).fsk();
    let (centres, margins) = profile::Spectrum::new(audio, false).centres();
    Ok((
        p,
        runs,
        fsk,
        (centres.into_vec(), margins.into_vec()),
        profile::reply(audio, Arithmetic::from_id(arithmetic)?)?,
        profile::reply_tones(audio, Arithmetic::from_id(arithmetic)?)?,
    ))
}

pub struct Record<'a> {
    pub arithmetic_id: &'static str,
    pub times: [u64; 5],
    pub markers: &'a [markers::Marker],
    pub requests: &'a [Request],
    pub observations: &'a [Observation],
}

impl RxP1Rolling {
    pub fn new(
        audio: &[f32],
        arithmetic: &str,
        hop_s: f64,
        acquiring: bool,
        p1_controls: bool,
        linked: bool,
        mycall: Option<String>,
        strict: bool,
        observation_limit: usize,
    ) -> Result<Self, &'static str> {
        super::work::complete(Self::new_work(
            audio,
            arithmetic,
            hop_s,
            acquiring,
            p1_controls,
            linked,
            mycall,
            strict,
            observation_limit,
        ))
    }

    pub fn mycall(&self) -> &Option<String> {
        &self.mycall
    }
    pub fn strict(&self) -> bool {
        self.strict
    }
    pub fn record(&self) -> Record<'_> {
        Record {
            arithmetic_id: self.arithmetic.id(),
            times: self.times,
            markers: &self.marker,
            requests: &self.requests,
            observations: &self.observations,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_read_returns_typed_record() {
        let mut rx = RxP1Rolling::new(
            &[],
            super::super::identity::SCALAR,
            0.5,
            false,
            true,
            false,
            None,
            false,
            4,
        )
        .unwrap();
        assert!(rx.advance(None, None).unwrap().is_none());
        let record = rx.record();
        assert_eq!(record.arithmetic_id, super::super::identity::SCALAR);
        assert!(record.requests.is_empty());
        assert!(record.observations.is_empty());
        assert!(record.markers.is_empty());
        assert!(rx.advance(None, None).unwrap().is_none());
        assert!(matches!(
            rx.advance(Some((0, 0, 0)), None),
            Err("unsolicited decoder result")
        ));
    }

    #[test]
    fn supplied_result_validation_preserves_pending_request() {
        let mut rx = RxP1Rolling::new(
            &[],
            super::super::identity::SCALAR,
            0.5,
            false,
            true,
            false,
            None,
            false,
            4,
        )
        .unwrap();
        rx.pending = Some(Request {
            kind: "control",
            start: 0,
            end: 0,
            t0: 0.0,
            dur: 0.12,
            centre: None,
        });
        assert!(matches!(
            rx.advance(None, Some(vec![])),
            Err("wrong decoder result kind")
        ));
        assert!(matches!(
            rx.advance(Some((6, 0, 0)), None),
            Err("invalid supplied decoder records")
        ));
        assert!(rx.pending.is_some());
    }
}
