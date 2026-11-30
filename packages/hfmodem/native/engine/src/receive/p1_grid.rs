// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use super::coordinates::Frequency;
use super::p1_hann::{HannBank, Profile};
use super::p1_tones::{Arithmetic, MAX_SAMPLES, MarkSpace, Readout, StreamPair};
use super::p1_words::{self, BITS};
use super::work::{Lease, lease, leased};
use arrayvec::ArrayVec;

const FS: f64 = 48000.0;
const SEARCH: f64 = 0.045;
const TAIL: usize = 2;
const MAX_TRIALS: usize = 4096;
const MAX_TRACE_SCORES: usize = 2_000_000;
pub const STAGES: [&str; 4] = [
    "RX_STAGE:p1.front_end:v1",
    "RX_STAGE:p1.sync_timing:v1",
    "RX_STAGE:p1.demod_softs:v1",
    "RX_STAGE:p1.decision:v1",
];

pub struct Config {
    pub baud: usize,
    pub duration: f64,
    pub frequencies: [Frequency; 2],
    pub threshold: f64,
    pub msb_first: bool,
    pub stop_first: bool,
}

pub struct Trial {
    pub position: f64,
    pub bounds: (usize, usize),
    pub scores: Lease<f64>,
    pub winner: Option<usize>,
    pub margin: Option<f64>,
    pub bits: Option<[u8; BITS]>,
    pub bit_margins: Option<[f64; BITS]>,
    pub cs: Option<(usize, u32, u8)>,
    pub excess: Option<f64>,
    pub reason: &'static str,
}

#[derive(Default)]
pub struct Counts {
    pub series_requests: usize,
    pub series_evaluations: usize,
    pub tone_requests: usize,
    pub tone_evaluations: usize,
    pub eye_requests: usize,
    pub eye_evaluations: usize,
    pub profile_evaluations: usize,
    pub unique_series_keys: usize,
    pub unique_tone_keys: usize,
    pub unique_eye_keys: usize,
}

pub struct Grid {
    pub trials: Lease<Trial>,
    pub selected: Option<usize>,
    pub counts: Counts,
}

struct Boundary {
    first: usize,
    partial: Lease<[f32; 2]>,
    scores: Lease<Option<f64>>,
}

/// At most 0.11 s of 2 ms steps, so 56 positions and rounding's one more.
pub fn anchored_positions(length: usize, since_tx: i64) -> ArrayVec<f64, 64> {
    let lo = 0.0f64.max(0.020 - since_tx as f64 / FS);
    let hi = (0.130 - since_tx as f64 / FS).min((length as f64 - 0.12 * FS) / FS);
    let mut at = lo;
    let mut positions = ArrayVec::new();
    while at <= hi {
        positions.push(at);
        at += 0.002;
    }
    positions
}

fn bounds(length: usize, position: f64, duration: f64) -> (usize, usize) {
    let lo = ((position - SEARCH) * FS).trunc().max(0.0) as usize;
    let hi = (((position + duration) + SEARCH) * FS)
        .trunc()
        .min(length as f64) as usize;
    (lo, hi)
}

fn sum12(x: &[f64; BITS]) -> f64 {
    let mut result = ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
    for v in &x[8..] {
        result += v;
    }
    0.0 + result
}

fn score(
    tones: &[[f32; 2]],
    start: usize,
    hi: usize,
    sps: usize,
    boundary: Option<&Boundary>,
) -> f64 {
    let eye = std::array::from_fn(|j| {
        let [m, s] = tones[start + j * sps];
        (m as f64 - s as f64).abs()
    });
    let mut tail = -0.0;
    for j in 0..TAIL {
        let p = start + (BITS + j) * sps;
        let [m, s] = if p >= hi {
            [0.0; 2]
        } else if p + sps > hi {
            let b = boundary.unwrap();
            b.partial[p - (hi - sps + 1)]
        } else {
            tones[p]
        };
        tail += m as f64 + s as f64;
    }
    sum12(&eye) - (0.0 + tail)
}

fn median(mut values: Lease<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 0 {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    } else {
        values[n / 2]
    }
}

fn excess(profile: &Profile, position: f64) -> f64 {
    let mut values = lease(profile.p1.len());
    values.extend(
        profile
            .p1
            .iter()
            .zip(&profile.centres)
            .filter_map(|(&value, &t)| (t >= position && t <= position + 0.12).then_some(value)),
    );
    median(values)
}

pub fn read(
    audio: &[f32],
    positions: &[f64],
    config: &Config,
    arithmetic: Arithmetic,
) -> Result<Grid, &'static str> {
    super::work::complete(read_work(
        audio,
        positions,
        config,
        &mut MarkSpace::request(arithmetic),
    ))
}

pub async fn read_work(
    audio: &[f32],
    positions: &[f64],
    config: &Config,
    marks: &mut MarkSpace<'_, impl StreamPair>,
) -> Result<Grid, &'static str> {
    read_with_work(audio, positions, config, marks, async || {
        let mut bank = HannBank::new_work(0, audio.len(), 0).await?;
        bank.push_work(0, audio).await?;
        let profile = bank.profile_work(0, audio.len(), false).await?;
        bank.clear_cache_work().await;
        Ok(profile)
    })
    .await
}

/// The grid read with its owners supplied: `marks` holds the 1400/1600 Hz
/// bank, `profile` gives the Hann profile of `audio`, asked at most once and
/// only when a trial decodes.
pub(crate) async fn read_with_work(
    audio: &[f32],
    positions: &[f64],
    config: &Config,
    marks: &mut MarkSpace<'_, impl StreamPair>,
    profile: impl AsyncFnOnce() -> Result<Profile, &'static str>,
) -> Result<Grid, &'static str> {
    let mut profile_source = Some(profile);
    if audio.len() > MAX_SAMPLES
        || positions.len() > MAX_TRIALS
        || !matches!(config.baud, 100 | 200)
        || !config.duration.is_finite()
        || config.duration < 0.0
        || config.duration > 16.0
        || !config.threshold.is_finite()
        || positions
            .iter()
            .any(|p| !p.is_finite() || *p < 0.0 || *p > 16.0)
    {
        return Err("invalid CS grid geometry, positions or threshold");
    }
    let sps = 48000 / config.baud;
    let ranges = leased(
        positions
            .iter()
            .map(|&p| bounds(audio.len(), p, config.duration)),
    );
    let trace_scores: usize = ranges
        .iter()
        .map(|&(lo, hi)| {
            if hi >= lo + BITS * sps {
                hi - lo - BITS * sps + 1
            } else {
                0
            }
        })
        .sum();
    if trace_scores > MAX_TRACE_SCORES {
        return Err("CS grid trace exceeds score limit");
    }
    let mut result = Grid {
        trials: lease(positions.len()),
        selected: None,
        counts: Counts::default(),
    };
    let mut tones = Lease::default();
    let mut interior = super::work::collect(std::iter::repeat_n(
        None,
        audio.len().saturating_sub((BITS + TAIL) * sps) + 1,
    ))
    .await;
    // By `hi`, in first use; a trial finds its own once.
    let mut boundaries: Lease<(usize, Boundary)> = lease(positions.len());
    let mut profile = None;
    for (&position, &(lo, hi)) in positions.iter().zip(&ranges) {
        super::work::checkpoint().await;
        let mut trial = Trial {
            position,
            bounds: (lo, hi),
            scores: Lease::default(),
            winner: None,
            margin: None,
            bits: None,
            bit_margins: None,
            cs: None,
            excess: None,
            reason: "short",
        };
        if hi < lo + BITS * sps {
            result.trials.push(trial);
            continue;
        }
        if tones.is_empty() {
            tones = marks
                .bank_for_work(config.frequencies, 0, audio, 0, 0..audio.len())
                .await?
                .read_work(0, audio.len(), sps, false, Readout::Magnitudes)
                .await?
                .magnitudes;
            result.counts.series_evaluations += 1;
            result.counts.tone_evaluations += tones.len();
        }
        let last = hi - BITS * sps;
        result.counts.series_requests += 1;
        result.counts.tone_requests += hi - lo + (TAIL - 1) * sps + 1;
        trial.scores = lease(last - lo + 1);
        let mut boundary = None;
        for start in lo..=last {
            if (start - lo) % 64 == 0 {
                super::work::checkpoint().await;
            }
            result.counts.eye_requests += 1;
            let value = if start + (BITS + TAIL) * sps <= hi {
                *interior[start].get_or_insert_with(|| {
                    result.counts.eye_evaluations += 1;
                    score(&tones, start, hi, sps, None)
                })
            } else {
                let found =
                    *boundary.get_or_insert_with(|| boundaries.iter().position(|(h, _)| *h == hi));
                let b = if let Some(b) = found {
                    b
                } else {
                    let begin = hi - sps + 1;
                    let partial = marks
                        .bank_for_work(
                            config.frequencies,
                            begin as i64,
                            &audio[begin..hi],
                            begin as i64,
                            0..hi - begin,
                        )
                        .await?
                        .read_work(begin as i64, 2 * sps - 2, sps, true, Readout::Magnitudes)
                        .await?
                        .magnitudes;
                    let first = hi.saturating_sub((BITS + TAIL) * sps - 1);
                    let mut scores = lease(last - first + 1);
                    scores.resize(last - first + 1, None);
                    boundaries.push((
                        hi,
                        Boundary {
                            first,
                            partial,
                            scores,
                        },
                    ));
                    result.counts.series_evaluations += 1;
                    result.counts.tone_evaluations += sps - 1;
                    boundary = Some(Some(boundaries.len() - 1));
                    boundaries.len() - 1
                };
                let b = &mut boundaries[b].1;
                let i = start - b.first;
                if b.scores[i].is_none() {
                    b.scores[i] = Some(score(&tones, start, hi, sps, Some(b)));
                    result.counts.eye_evaluations += 1;
                }
                b.scores[i].unwrap()
            };
            if !value.is_finite() {
                return Err("nonfinite CS eye score");
            }
            trial.scores.push(value);
        }
        let mut winner = 0;
        for j in 1..trial.scores.len() {
            if trial.scores[j] > trial.scores[winner] {
                winner = j;
            }
            if j % 128 == 127 {
                super::work::checkpoint().await;
            }
        }
        let mut runner = f64::NEG_INFINITY;
        for (j, &v) in trial.scores.iter().enumerate() {
            if j != winner {
                runner = runner.max(v);
            }
            if j % 128 == 127 {
                super::work::checkpoint().await;
            }
        }
        let start = lo + winner;
        let bit_margins = std::array::from_fn(|j| {
            let [m, s] = tones[start + j * sps];
            m as f64 - s as f64
        });
        let bits = bit_margins.map(|d| u8::from(d > 0.0));
        let cs = p1_words::nearest(&bits, config.msb_first);
        trial.winner = Some(start);
        trial.margin = Some(trial.scores[winner] - runner);
        trial.bits = Some(bits);
        trial.bit_margins = Some(bit_margins);
        trial.cs = Some(cs);
        trial.reason = "errors";
        if cs.1 == 0 {
            if let Some(source) = profile_source.take_if(|_| profile.is_none()) {
                profile = Some(source().await?);
                result.counts.profile_evaluations += 1;
            }
            let level = excess(profile.as_ref().unwrap(), position);
            trial.excess = Some(level);
            trial.reason = if level >= config.threshold {
                "accepted"
            } else {
                "low-excess"
            };
            if level >= config.threshold && result.selected.is_none() {
                result.selected = Some(result.trials.len());
            }
        }
        result.trials.push(trial);
        if result.selected.is_some() && config.stop_first {
            break;
        }
    }
    result.counts.unique_series_keys = usize::from(!tones.is_empty()) + boundaries.len();
    result.counts.unique_tone_keys = tones.len()
        + boundaries
            .iter()
            .map(|(_, b)| b.partial.len())
            .sum::<usize>();
    for chunk in interior.chunks(128) {
        result.counts.unique_eye_keys += chunk.iter().filter(|v| v.is_some()).count();
        super::work::checkpoint().await;
    }
    for (_, b) in boundaries.iter() {
        for chunk in b.scores.chunks(128) {
            result.counts.unique_eye_keys += chunk.iter().filter(|v| v.is_some()).count();
            super::work::checkpoint().await;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_production_order() {
        let x = [
            1e16, 1.0, -1e16, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
        ];
        assert_eq!(sum12(&x), 52.0);
    }
}
