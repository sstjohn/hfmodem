// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Each served read kind on the landed kernels, as N4026's live reads called
//! them (`p1_live.rs:282–570`), with the shared banks as owners.

use std::cell::RefCell;

use arrayvec::ArrayVec;

use super::banks::{HannArena, HannWork, StreamTones, ToneScratch};
use super::history::History;
use crate::boundary::{
    Acquired, Connect, Control, ControlSource, MemoryOp, OBSERVATIONS_MAX, Observation,
    ObservationKind, P1State, PROFILE_FRAMES_MAX, Packet, PacketMemory, Reply, RxOutputs, RxParams,
    RxRequest,
};
use crate::receive::coordinates::{Frequency, Span};
use crate::receive::p1_tones::{Arithmetic, MarkSpace, Readout, Series, StreamPair};
use crate::receive::spectral::FftCache;
use crate::receive::work::{Lease, lease};
use crate::receive::{p1_acquire, p1_call_scan, p1_control, p1_decision, p1_grid, p1_rolling};

const CAPACITY: &str = "output exceeds its schema capacity";

/// The worker-local stores one read reaches, and its own counters. A store is
/// borrowed only inside one synchronous call, never across a checkpoint.
pub(crate) struct Owners<'a> {
    pub(crate) history: &'a RefCell<History>,
    pub(crate) hann: &'a HannArena,
    /// The stream-origin mark/space bank, when the identity uses it, and
    /// the read's own scratch for it.
    pub(crate) tones: Option<(&'a RefCell<StreamTones>, &'a mut ToneScratch)>,
    pub(crate) generation: u64,
    /// The history floor when the read began.
    pub(crate) floor: i64,
    pub(crate) arithmetic: Arithmetic,
    pub(crate) hann_work: &'a mut HannWork,
    pub(crate) tone_blocks: &'a mut u64,
    /// The semantic state a packet read proposes against, as it stood when
    /// the read began.
    pub(crate) state: &'a P1State,
}

/// `audio` is the request's support with zeros outside `valid`. A packet read
/// also returns the memory it proposes; nothing changes until it is committed.
pub(crate) async fn serve_work(
    req: &RxRequest,
    support: Span,
    valid: Span,
    audio: &[f32],
    owners: Owners<'_>,
) -> Result<(RxOutputs, Option<PacketMemory>), &'static str> {
    FftCache.live_limits();
    let Owners {
        history,
        hann,
        tones,
        generation,
        floor,
        arithmetic,
        hann_work,
        tone_blocks,
        state,
    } = owners;
    let mut reader = tones.map(|(tones, scratch)| Reader {
        tones,
        scratch,
        history,
        support,
        valid,
        built: tone_blocks,
    });
    let mut marks = MarkSpace::new(arithmetic, reader.as_mut());
    let mut proposal = None;
    let outputs = match &req.params {
        RxParams::Profile => {
            let p = hann
                .profile_work(
                    history,
                    generation,
                    support.start,
                    audio.len(),
                    valid,
                    floor,
                    hann_work,
                )
                .await?;
            if p.p1.len() > PROFILE_FRAMES_MAX {
                return Err(CAPACITY);
            }
            RxOutputs::Profile {
                p1: p.p1.into_vec(),
                wide: p.wide.into_vec(),
                centres: p.centres.into_vec(),
            }
        }
        RxParams::Grid {
            since_tx,
            positions_s,
            threshold,
        } => {
            let frequencies = frequencies(req)?;
            let positions = if positions_s.is_empty() {
                p1_grid::anchored_positions(audio.len(), *since_tx)
            } else {
                positions_s.clone()
            };
            let config = p1_grid::Config {
                baud: 100,
                duration: req.common.duration_s,
                frequencies,
                threshold: *threshold,
                msb_first: false,
                stop_first: true,
            };
            let g = p1_grid::read_with_work(audio, &positions, &config, &mut marks, async || {
                hann.profile_work(
                    history,
                    generation,
                    support.start,
                    audio.len(),
                    valid,
                    floor,
                    hann_work,
                )
                .await
            })
            .await?;
            RxOutputs::Grid {
                selected: g.selected.map(|i| {
                    let t = &g.trials[i];
                    (control(t.cs.unwrap()), t.position, t.excess.unwrap())
                }),
                trials: g.trials.len() as u32,
            }
        }
        RxParams::Acquire {
            at_s,
            duration_s,
            span_s,
        } => {
            let (range, consumed) =
                p1_acquire::acquire_support(audio.len(), *at_s, *duration_s, *span_s)?;
            let x = widened(audio, range, consumed).await;
            let a = p1_acquire::acquire_work(
                &mut FftCache,
                consumed.then_some(x.as_slice()),
                range,
                *span_s,
                req.common.acquire_hop_s,
            )
            .await?;
            RxOutputs::Acquire {
                acquired: a.result.map(|(c, off, s)| Acquired {
                    control: c as u32,
                    offset_s: off as f64 / 48000.0,
                    sense: s,
                }),
                trials: a.trials.len() as u32,
            }
        }
        RxParams::Timing { at_s } => {
            let (range, consumed) = p1_acquire::timing_support(audio.len(), *at_s)?;
            let x = widened(audio, range, consumed).await;
            let t = p1_acquire::time_dev_work(
                &mut FftCache,
                consumed.then_some(x.as_slice()),
                range,
                *at_s,
            )
            .await?;
            RxOutputs::Timing(t.result)
        }
        RxParams::Rolling {
            acquiring,
            linked,
            mycall,
            strict,
            cs_max_errors,
        } => {
            let mycall = (!mycall.is_empty())
                .then(|| std::str::from_utf8(mycall).map(str::to_owned))
                .transpose()
                .map_err(|_| "callsign is not ASCII")?;
            let (robust, normal) = match &mycall {
                Some(call) => p1_call_scan::call_images(call)?,
                None => (Vec::new(), Vec::new()),
            };
            let mut scanner = p1_rolling::RxP1Rolling::new_work(
                audio,
                arithmetic.id(),
                0.5,
                *acquiring,
                true,
                *linked,
                mycall,
                *strict,
                OBSERVATIONS_MAX,
            )
            .await
            .map_err(|_| "invalid rolling descriptor")?;
            scanner.live_config(
                *cs_max_errors as usize,
                req.common.acquire_hop_s,
                req.common.acquire_span_s,
            );
            scanner.complete_work(&robust, &normal, &mut marks).await?;
            RxOutputs::Rolling(observations(scanner.record().observations).await?)
        }
        RxParams::Control { at_s } => {
            let (control, source) = if *at_s > audio.len() as f64 / 48000.0 {
                (None, None)
            } else {
                let c = p1_control::read_work(audio, *at_s, "session", &mut marks).await?;
                let source = c.source.map(|s| match s {
                    "head" => ControlSource::Head,
                    _ => ControlSource::Anchor,
                });
                (c.cs.map(self::control), source)
            };
            RxOutputs::Control { control, source }
        }
        RxParams::Packet => {
            let p = p1_decision::expected_work(&state.memory, audio, &mut marks).await?;
            let outputs = packet(&p, state.memory_version)?;
            proposal = Some(p.state);
            outputs
        }
    };
    Ok((outputs, proposal))
}

/// The stream bank as one request's kernels see it: request-local spans,
/// read with zeros outside the request's valid samples and the span held.
///
/// A read yields at its own checkpoints. S1a counted each stream read inside
/// the unit that began it, so the polls that end inside one are not units.
struct Reader<'a> {
    tones: &'a RefCell<StreamTones>,
    scratch: &'a mut ToneScratch,
    history: &'a RefCell<History>,
    support: Span,
    valid: Span,
    built: &'a mut u64,
}

impl StreamPair for Reader<'_> {
    async fn read(
        &mut self,
        start: i64,
        length: usize,
        held: (i64, i64),
        sps: usize,
        readout: Readout,
    ) -> Result<Series, &'static str> {
        let origin = self.support.start;
        let lo = (origin + held.0).max(self.valid.start);
        let hi = (origin + held.1).min(self.valid.end).max(lo);
        let read = self.scratch.read_work(
            self.tones,
            self.history,
            Span::new(origin + start, length)?,
            Span::new(lo, (hi - lo) as usize)?,
            sps,
            readout,
        );
        let mut read = std::pin::pin!(read);
        let (series, built) = std::future::poll_fn(|cx| {
            let poll = read.as_mut().poll(cx);
            if poll.is_pending() {
                crate::receive::work::within_unit();
            }
            poll
        })
        .await?;
        *self.built += built;
        Ok(series)
    }
}

/// The reference's transaction record (N4026 `p1_decision.rs:183–229`) as
/// outputs, with the memory version a commit of it makes.
pub(super) fn packet(p: &p1_decision::Proposal, base: u64) -> Result<RxOutputs, &'static str> {
    let mut ops = ArrayVec::new();
    let mut op = |o| ops.try_push(o).map_err(|_| CAPACITY);
    for a in &p.additions {
        let baud = a.baud as u16;
        op(MemoryOp::Append {
            baud,
            copy_id: a.copy.id,
        })?;
        if let Some(copy_id) = a.evicted {
            op(MemoryOp::Eviction { baud, copy_id })?;
        }
        if a.selected.is_some() {
            op(MemoryOp::Clear)?;
        }
    }
    let packet = if let Some(o) = &p.ordinary {
        op(MemoryOp::Clear)?;
        Some(Packet {
            payload: ArrayVec::try_from(o.payload.as_slice()).map_err(|_| CAPACITY)?,
            status: o.status,
            header: o.header,
            baud: o.baud as u16,
            inverted: o.invert,
            breakin: o.breakin,
            start: Some(o.start as i64),
            combine_origin_bits: None,
        })
    } else if let Some(c) = p.additions.last().and_then(|a| a.selected.as_ref()) {
        let status = c.row[c.row.len() - 3];
        let mut payload = ArrayVec::new();
        for &b in c.row[1..c.row.len() - 3]
            .iter()
            .filter(|&&b| matches!((status >> 2) & 3, 1 | 2) || b != 0x1e)
        {
            payload.try_push(b).map_err(|_| CAPACITY)?;
        }
        Some(Packet {
            payload,
            status,
            header: c.row[0],
            baud: c.baud as u16,
            inverted: c.invert,
            breakin: false,
            start: None,
            combine_origin_bits: Some(c.origin as u8),
        })
    } else {
        None
    };
    Ok(RxOutputs::Packet {
        packet,
        ops,
        memory_version: base.checked_add(1).ok_or("memory generation overflow")?,
    })
}

fn frequencies(req: &RxRequest) -> Result<[Frequency; 2], &'static str> {
    let [a, b] = req.common.frequencies;
    let f = |r: crate::boundary::Rational| Frequency::new(r.num(), u64::from(r.den()));
    Ok([f(a)?, f(b)?])
}

async fn widened(
    audio: &[f32],
    (lo, hi): (i64, i64),
    consumed: bool,
) -> crate::receive::work::Lease<f64> {
    if consumed {
        crate::receive::work::collect(audio[lo as usize..hi as usize].iter().map(|&x| x as f64))
            .await
    } else {
        Default::default()
    }
}

fn control((index, errors, sense): (usize, u32, u8)) -> Control {
    Control {
        index: index as u8,
        errors: errors as u8,
        sense,
    }
}

fn bytes<const N: usize>(s: &str) -> Result<ArrayVec<u8, N>, &'static str> {
    ArrayVec::try_from(s.as_bytes()).map_err(|_| CAPACITY)
}

/// Converts 128 observations a poll, inside the unit S1a ended the read with.
pub(super) async fn observations(
    from: &[p1_rolling::Observation],
) -> Result<Vec<Observation>, &'static str> {
    if from.len() > OBSERVATIONS_MAX {
        return Err(CAPACITY);
    }
    let mut out = lease(from.len());
    for chunk in from.chunks(128) {
        for o in chunk {
            out.push(observation(o)?);
        }
        crate::receive::work::split().await;
    }
    Ok(out.into_vec())
}

/// Gives a released output's vectors back to the pool installed, so the
/// next read publishing one allocates nothing.
pub(super) fn recycle(outputs: RxOutputs) {
    match outputs {
        RxOutputs::Profile { p1, wide, centres } => {
            for v in [p1, wide, centres] {
                drop(Lease::from(v));
            }
        }
        RxOutputs::Rolling(observations) => drop(Lease::from(observations)),
        _ => {}
    }
}

fn observation(o: &p1_rolling::Observation) -> Result<Observation, &'static str> {
    let blank = |t_s, kind| Observation {
        t_s,
        kind,
        control: None,
        acquired: false,
        connect: None,
        packet: None,
        reply: None,
    };
    Ok(match o {
        p1_rolling::Observation::Control(t, (index, errors, sense), acquired) => {
            let kind = if *index >= 4 && !acquired {
                ObservationKind::Unassigned
            } else {
                ObservationKind::Cs
            };
            Observation {
                control: Some(Control {
                    index: *index as u8,
                    errors: *errors as u8,
                    sense: *sense as u8,
                }),
                acquired: *acquired,
                ..blank(*t, kind)
            }
        }
        p1_rolling::Observation::Connect(
            t,
            (variant, callsign, inverted, offset_hz, errors),
            kind,
        ) => {
            let kind = match *kind {
                "search" => ObservationKind::Search,
                "connect" => ObservationKind::Connect,
                "callb" => ObservationKind::CallB,
                _ => return Err("unknown rolling connect kind"),
            };
            Observation {
                connect: Some(Connect {
                    variant: bytes(variant)?,
                    callsign: bytes(callsign)?,
                    inverted: *inverted,
                    offset_hz: *offset_hz,
                    errors: *errors as u8,
                }),
                ..blank(*t, kind)
            }
        }
        p1_rolling::Observation::Packet(start, p) => Observation {
            packet: Some(Packet {
                payload: ArrayVec::try_from(p.payload.as_slice()).map_err(|_| CAPACITY)?,
                status: p.status,
                header: p.header,
                baud: p.baud as u16,
                inverted: p.invert,
                breakin: p.breakin,
                start: Some(*start as i64),
                combine_origin_bits: None,
            }),
            ..blank(*start as f64 / 48000.0, ObservationKind::Packet)
        },
        p1_rolling::Observation::Presence(t, reply) => Observation {
            reply: reply.map(|[ms, concurrency, weaker_db]| Reply {
                ms,
                concurrency,
                weaker_db,
            }),
            ..blank(
                *t,
                if reply.is_some() {
                    ObservationKind::P1Reply
                } else {
                    ObservationKind::Fsk
                },
            )
        },
    })
}
