// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use std::{
    mem::align_of,
    panic::{AssertUnwindSafe, catch_unwind},
    slice,
};

#[inline(always)]
fn logaddexp(x: f64, y: f64) -> f64 {
    let difference = x - y;
    if difference > 0. {
        x + (-difference).exp().ln_1p()
    } else if difference <= 0. {
        y + difference.exp().ln_1p()
    } else {
        x + y
    }
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vvexp(output: *mut f64, input: *const f64, n: *const i32);
    fn vvlog1p(output: *mut f64, input: *const f64, n: *const i32);
}

fn logaddexp_batch(x: &[f64], y: &[f64], output: &mut [f64], scratch: &mut [f64]) {
    #[cfg(target_os = "macos")]
    {
        for ((&a, &b), difference) in x.iter().zip(y).zip(scratch.iter_mut()) {
            *difference = -(a - b).abs();
        }
        let n = i32::try_from(x.len()).expect("component batch fits i32");
        unsafe {
            vvexp(output.as_mut_ptr(), scratch.as_ptr(), &n);
            vvlog1p(scratch.as_mut_ptr(), output.as_ptr(), &n);
        }
        for (((&a, &b), value), &correction) in x.iter().zip(y).zip(output).zip(scratch.iter()) {
            let difference = a - b;
            *value = if difference.is_nan() {
                a + b
            } else {
                (if difference > 0. { a } else { b }) + correction
            };
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = scratch;
        for ((&a, &b), value) in x.iter().zip(y).zip(output) {
            *value = logaddexp(a, b);
        }
    }
}

fn metrics(edges: &[f64], rows: &mut [f64], n: usize, interval: usize) {
    metrics_with(rows, n, interval, |t, direction, state, branch| {
        edges[t * 32 + direction * 16 + state * 2 + branch]
    });
}

fn metrics_with(
    rows: &mut [f64],
    n: usize,
    interval: usize,
    edge: impl Fn(usize, usize, usize, usize) -> f64,
) {
    for t in 0..n {
        let mut left = [0.; 16];
        let mut right = [0.; 16];
        for direction in 0..2 {
            for state in 0..8 {
                let (a, b) = if direction == 0 {
                    let previous = (state & 3) << 1;
                    (previous, previous | 1)
                } else {
                    let tail = state >> 1;
                    let input = ((state >> 1) ^ state) & 1;
                    ((input << 2) | tail, ((input ^ 1) << 2) | tail)
                };
                let previous = t * 16 + direction * 8;
                left[direction * 8 + state] = rows[previous + a] + edge(t, direction, state, 0);
                right[direction * 8 + state] = rows[previous + b] + edge(t, direction, state, 1);
            }
        }
        let mut result = [0.; 16];
        logaddexp_batch(&left, &right, &mut result, &mut [0.; 16]);
        for direction in 0..2 {
            let row = &mut result[direction * 8..direction * 8 + 8];
            if (t + 1) % interval == 0 {
                let norm = row[1..].iter().fold(row[0], |acc, &x| logaddexp(acc, x));
                for value in row.iter_mut() {
                    *value -= norm;
                }
            }
            rows[(t + 1) * 16 + direction * 8..(t + 1) * 16 + direction * 8 + 8]
                .copy_from_slice(row);
        }
    }
}

/// Query with ABI zero and null buffers returns ABI 1.
///
/// # Safety
/// Non-query buffers must be live aligned disjoint allocations of their declared
/// lengths. Edges are read-only; metrics are exclusively writable for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn p4component_metrics_v1(
    abi: u32,
    n: usize,
    edges: *const f64,
    edges_len: usize,
    rows: *mut f64,
    rows_len: usize,
    interval: usize,
) -> i32 {
    if abi == 0 && n == 0 && edges.is_null() && rows.is_null() {
        return 1;
    }
    if abi != 1 {
        return -1;
    }
    let Some(edge_bytes) = edges_len.checked_mul(8) else {
        return -2;
    };
    let Some(row_bytes) = rows_len.checked_mul(8) else {
        return -2;
    };
    let Some(edge_end) = (edges as usize).checked_add(edge_bytes) else {
        return -2;
    };
    let Some(row_end) = (rows as usize).checked_add(row_bytes) else {
        return -2;
    };
    if n == 0
        || n.checked_mul(32) != Some(edges_len)
        || n.checked_add(1).and_then(|v| v.checked_mul(16)) != Some(rows_len)
        || edges.is_null()
        || rows.is_null()
        || (edges as usize) % align_of::<f64>() != 0
        || (rows as usize) % align_of::<f64>() != 0
        || edge_bytes > isize::MAX as usize
        || row_bytes > isize::MAX as usize
        || (edges as usize) < row_end && (rows as usize) < edge_end
        || !matches!(interval, 1 | 32)
    {
        return -2;
    }
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        metrics(
            slice::from_raw_parts(edges, edges_len),
            slice::from_raw_parts_mut(rows, rows_len),
            n,
            interval,
        );
    })) {
        Ok(()) => 0,
        Err(_) => -3,
    }
}

fn parity(state: usize, input: usize) -> usize {
    (input ^ (state >> 1) ^ (state >> 2)) & 1
}

fn next(state: usize, input: usize) -> usize {
    (((input ^ (state >> 1) ^ state) & 1) << 2) | (state >> 1)
}

struct DecodeWorkspace {
    parity_cached: bool,
    inputs: Vec<[f64; 2]>,
    parity_logs: Vec<[f64; 2]>,
    arguments: Vec<f64>,
    probabilities: Vec<f64>,
    zeros: Vec<f64>,
    scratch: Vec<f64>,
    gamma: Vec<f64>,
    rows: Vec<f64>,
    marginal: Vec<f64>,
    branch: Vec<f64>,
    reduced: Vec<f64>,
}

impl DecodeWorkspace {
    fn new(n: usize) -> Self {
        Self {
            parity_cached: false,
            inputs: vec![[0.; 2]; n],
            parity_logs: vec![[0.; 2]; n],
            arguments: vec![0.; 4 * n],
            probabilities: vec![0.; 4 * n],
            zeros: vec![0.; 4 * n],
            scratch: vec![0.; 4 * n],
            gamma: vec![0.; n * 16],
            rows: vec![0.; (n + 1) * 16],
            marginal: vec![0.; 2 * n],
            branch: vec![0.; 2 * n],
            reduced: vec![0.; 2 * n],
        }
    }
}

fn decode(
    systematic: &[f64],
    par: &[f64],
    prior: &[f64],
    initial: i32,
    end: i32,
    parity_output: bool,
    output: &mut [f64],
) -> Result<(), i32> {
    let mut work = DecodeWorkspace::new(systematic.len());
    decode_with(
        systematic,
        par,
        prior,
        initial,
        end,
        parity_output,
        output,
        &mut work,
        false,
    )
}

fn decode_with(
    systematic: &[f64],
    par: &[f64],
    prior: &[f64],
    initial: i32,
    end: i32,
    parity_output: bool,
    output: &mut [f64],
    work: &mut DecodeWorkspace,
    cache_parity: bool,
) -> Result<(), i32> {
    let n = systematic.len();
    let DecodeWorkspace {
        parity_cached,
        inputs,
        parity_logs,
        arguments,
        probabilities,
        zeros,
        scratch,
        gamma,
        rows,
        marginal,
        branch,
        reduced,
    } = work;
    let width = if cache_parity && *parity_cached { 1 } else { 2 };
    for t in 0..n {
        arguments[width * t] = -(systematic[t] + prior[t]).abs();
        if width == 2 {
            arguments[width * t + 1] = -par[t].abs();
        }
    }
    logaddexp_batch(
        &zeros[..width * n],
        &arguments[..width * n],
        &mut probabilities[..width * n],
        &mut scratch[..width * n],
    );
    let mut largest = 0_f64;
    for t in 0..n {
        let local = systematic[t] + prior[t];
        let correction = probabilities[width * t];
        inputs[t] = [
            -((-local).max(0.) + correction),
            -(local.max(0.) + correction),
        ];
        if width == 2 {
            let correction = probabilities[width * t + 1];
            parity_logs[t] = [
                -((-par[t]).max(0.) + correction),
                -(par[t].max(0.) + correction),
            ];
        }
        let a = [
            inputs[t][0] + parity_logs[t][0],
            inputs[t][1] + parity_logs[t][1],
        ];
        let b = [
            inputs[t][0] + parity_logs[t][1],
            inputs[t][1] + parity_logs[t][0],
        ];
        for &value in a.iter().chain(&b) {
            if !value.is_finite() {
                return Err(-4);
            }
            largest = largest.max(value.abs());
        }
        gamma[t * 16..t * 16 + 16].copy_from_slice(&[
            a[0], a[1], a[0], a[1], b[0], b[1], b[0], b[1], b[0], b[1], b[0], b[1], a[0], a[1],
            a[0], a[1],
        ]);
    }
    for state in 0..8 {
        rows[state] = if initial < 0 {
            -8_f64.ln()
        } else if state == initial as usize {
            0.
        } else {
            f64::NEG_INFINITY
        };
        rows[8 + state] = if end < 0 || state == end as usize {
            0.
        } else {
            f64::NEG_INFINITY
        };
    }
    *parity_cached = cache_parity;
    metrics_with(
        rows,
        n,
        if largest < 1e6 { 32 } else { 1 },
        |t, direction, state, branch| {
            if direction == 0 {
                let previous = ((state & 3) << 1) | branch;
                let input = ((state >> 2) ^ state ^ branch) & 1;
                gamma[t * 16 + previous * 2 + input]
            } else {
                gamma[(n - 1 - t) * 16 + state * 2 + branch]
            }
        },
    );
    let mut paths = rows[n * 16] + rows[8];
    for state in 1..8 {
        paths = logaddexp(paths, rows[n * 16 + state] + rows[8 + state]);
    }
    if !paths.is_finite() {
        return Err(-4);
    }
    if !parity_output {
        for state in 0..8 {
            for t in 0..n {
                for input in 0..2 {
                    let alpha = rows[t * 16 + state];
                    let beta = rows[(n - 1 - t) * 16 + 8 + next(state, input)];
                    branch[2 * t + input] = (alpha + parity_logs[t][parity(state, input)]) + beta;
                }
            }
            if state == 0 {
                marginal.copy_from_slice(&branch);
            } else {
                logaddexp_batch(marginal, branch, reduced, &mut scratch[..2 * n]);
                std::mem::swap(marginal, reduced);
            }
        }
        for t in 0..n {
            let extrinsic = marginal[2 * t] - marginal[2 * t + 1];
            let posterior = extrinsic + (systematic[t] + prior[t]);
            if extrinsic.is_nan() || posterior.is_nan() {
                return Err(-4);
            }
            output[t] = posterior;
            output[n + t] = extrinsic;
        }
        return Ok(());
    }
    for t in 0..n {
        let mut marginal = [0.; 2];
        let mut parity_marginal = [0.; 2];
        let mut seen = [false; 2];
        for state in 0..8 {
            for input in 0..2 {
                let alpha = rows[t * 16 + state];
                let beta = rows[(n - 1 - t) * 16 + 8 + next(state, input)];
                let p = parity(state, input);
                let value = (alpha + parity_logs[t][p]) + beta;
                marginal[input] = if state == 0 {
                    value
                } else {
                    logaddexp(marginal[input], value)
                };
                if parity_output {
                    let value = (alpha + inputs[t][input]) + beta;
                    parity_marginal[p] = if seen[p] {
                        logaddexp(parity_marginal[p], value)
                    } else {
                        value
                    };
                    seen[p] = true;
                }
            }
        }
        let extrinsic = marginal[0] - marginal[1];
        let posterior = extrinsic + (systematic[t] + prior[t]);
        if extrinsic.is_nan() || posterior.is_nan() {
            return Err(-4);
        }
        output[t] = posterior;
        output[n + t] = extrinsic;
        if parity_output {
            output[2 * n + t] = parity_marginal[0] - parity_marginal[1];
        }
    }
    Ok(())
}

struct TurboWorkspace {
    interleaved: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
    exchange: Vec<f64>,
    posterior: Vec<f64>,
    work1: DecodeWorkspace,
    work2: DecodeWorkspace,
}

impl TurboWorkspace {
    fn new(sys: &[f64], order: &[usize]) -> Self {
        let n = sys.len();
        Self {
            interleaved: order.iter().map(|&i| sys[i]).collect(),
            first: vec![0.; 2 * n],
            second: vec![0.; 2 * n],
            exchange: vec![0.; n],
            posterior: vec![0.; n],
            work1: DecodeWorkspace::new(n),
            work2: DecodeWorkspace::new(n),
        }
    }

    fn iteration(
        &mut self,
        sys: &[f64],
        c1: &[f64],
        c2: &[f64],
        order: &[usize],
        prior: &mut [f64],
        trace: bool,
        mut callback: impl FnMut(u32, &[f64], &[f64]) -> bool,
    ) -> Result<bool, i32> {
        let n = sys.len();
        decode_with(
            sys,
            c1,
            prior,
            -1,
            -1,
            false,
            &mut self.first,
            &mut self.work1,
            true,
        )?;
        if trace && !callback(2, &self.first[..n], &self.first[n..]) {
            return Ok(false);
        }
        for j in 0..n {
            self.exchange[j] = self.first[n + order[j]];
        }
        decode_with(
            &self.interleaved,
            c2,
            &self.exchange,
            -1,
            -1,
            false,
            &mut self.second,
            &mut self.work2,
            true,
        )?;
        if trace && !callback(3, &self.second[..n], &self.second[n..]) {
            return Ok(false);
        }
        for j in 0..n {
            prior[order[j]] = self.second[n + j];
            self.posterior[order[j]] = self.second[j];
        }
        Ok(callback(1, &self.posterior, prior))
    }
}

fn turbo_with(
    sys: &[f64],
    c1: &[f64],
    c2: &[f64],
    order: &[usize],
    prior: &mut [f64],
    iterations: usize,
    trace: bool,
    mut callback: impl FnMut(u32, &[f64], &[f64]) -> bool,
) -> Result<(), i32> {
    let n = sys.len();
    let mut seen = vec![false; n];
    for &index in order {
        if index >= n || seen[index] {
            return Err(-2);
        }
        seen[index] = true;
    }
    if sys
        .iter()
        .chain(c1)
        .chain(c2)
        .chain(prior.iter())
        .any(|x| !x.is_finite())
    {
        return Err(-4);
    }
    let mut work = TurboWorkspace::new(sys, order);
    for _ in 0..iterations {
        if !callback(0, &[], &[])
            || !work.iteration(sys, c1, c2, order, prior, trace, &mut callback)?
        {
            break;
        }
    }
    Ok(())
}

type IterationCallback = unsafe extern "C" fn(u32, *const f64, *const f64) -> i32;

/// Query with ABI zero and null buffers returns ABI 1. The callback admits each
/// iteration (phase zero), then consumes its posterior and exchanged prior
/// (phase one). Returning zero pauses the stream at that boundary.
///
/// # Safety
/// Inputs and order must contain n aligned elements. Prior is exclusively
/// writable and disjoint from every input. Callback buffers live only until
/// the callback returns; no pointer or callback is retained after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn p4turbo_decode_v1(
    abi: u32,
    n: usize,
    systematic: *const f64,
    c1: *const f64,
    c2: *const f64,
    order: *const usize,
    prior: *mut f64,
    iterations: usize,
    trace: u32,
    callback: Option<IterationCallback>,
) -> i32 {
    if abi == 0
        && n == 0
        && systematic.is_null()
        && c1.is_null()
        && c2.is_null()
        && order.is_null()
        && prior.is_null()
        && callback.is_none()
    {
        return 1;
    }
    if abi != 1 {
        return -1;
    }
    let Some(bytes) = n.checked_mul(8) else {
        return -2;
    };
    let Some(prior_end) = (prior as usize).checked_add(bytes) else {
        return -2;
    };
    if n == 0
        || iterations == 0
        || trace > 1
        || callback.is_none()
        || prior.is_null()
        || (prior as usize) % align_of::<f64>() != 0
        || n.checked_add(1)
            .and_then(|v| v.checked_mul(32 * 8))
            .is_none_or(|v| v > isize::MAX as usize)
    {
        return -2;
    }
    for (input, alignment, length) in [
        (systematic as usize, align_of::<f64>(), bytes),
        (c1 as usize, align_of::<f64>(), bytes),
        (c2 as usize, align_of::<f64>(), bytes),
        (
            order as usize,
            align_of::<usize>(),
            match n.checked_mul(size_of::<usize>()) {
                Some(v) => v,
                None => return -2,
            },
        ),
    ] {
        let Some(end) = input.checked_add(length) else {
            return -2;
        };
        if input == 0
            || input % alignment != 0
            || length > isize::MAX as usize
            || input < prior_end && (prior as usize) < end
        {
            return -2;
        }
    }
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        let sys = slice::from_raw_parts(systematic, n);
        let c1 = slice::from_raw_parts(c1, n);
        let c2 = slice::from_raw_parts(c2, n);
        let order = slice::from_raw_parts(order, n);
        let prior = slice::from_raw_parts_mut(prior, n);
        let callback = callback.unwrap();
        turbo_with(
            sys,
            c1,
            c2,
            order,
            prior,
            iterations,
            trace != 0,
            |phase, posterior, prior| {
                callback(
                    phase,
                    if posterior.is_empty() {
                        std::ptr::null()
                    } else {
                        posterior.as_ptr()
                    },
                    if prior.is_empty() {
                        std::ptr::null()
                    } else {
                        prior.as_ptr()
                    },
                ) != 0
            },
        )
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(code)) => code,
        Err(_) => -3,
    }
}

/// Query with ABI zero and null buffers returns ABI 1.
///
/// # Safety
/// Inputs must each contain n aligned doubles. Output must be an aligned,
/// exclusively writable allocation disjoint from all three inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn p4component_decode_v1(
    abi: u32,
    n: usize,
    systematic: *const f64,
    parity: *const f64,
    prior: *const f64,
    initial: i32,
    end: i32,
    parity_output: u32,
    output: *mut f64,
    output_len: usize,
) -> i32 {
    if abi == 0
        && n == 0
        && systematic.is_null()
        && parity.is_null()
        && prior.is_null()
        && output.is_null()
    {
        return 1;
    }
    if abi != 1 {
        return -1;
    }
    let Some(bytes) = n.checked_mul(8) else {
        return -2;
    };
    let Some(output_bytes) = output_len.checked_mul(8) else {
        return -2;
    };
    let Some(output_end) = (output as usize).checked_add(output_bytes) else {
        return -2;
    };
    if n == 0
        || bytes > isize::MAX as usize
        || output_bytes > isize::MAX as usize
        || output.is_null()
        || (output as usize) % align_of::<f64>() != 0
        || parity_output > 1
        || !(-1..8).contains(&initial)
        || !(-1..8).contains(&end)
        || n.checked_mul(if parity_output == 0 { 2 } else { 3 }) != Some(output_len)
        || n.checked_add(1)
            .and_then(|v| v.checked_mul(16 * 8))
            .is_none_or(|v| v > isize::MAX as usize)
        || n.checked_mul(32 * 8)
            .is_none_or(|v| v > isize::MAX as usize)
    {
        return -2;
    }
    for input in [systematic, parity, prior] {
        let Some(input_end) = (input as usize).checked_add(bytes) else {
            return -2;
        };
        if input.is_null()
            || (input as usize) % align_of::<f64>() != 0
            || (input as usize) < output_end && (output as usize) < input_end
        {
            return -2;
        }
    }
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        decode(
            slice::from_raw_parts(systematic, n),
            slice::from_raw_parts(parity, n),
            slice::from_raw_parts(prior, n),
            initial,
            end,
            parity_output != 0,
            slice::from_raw_parts_mut(output, output_len),
        )
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(code)) => code,
        Err(_) => -3,
    }
}

#[repr(C)]
pub struct TurboRequest {
    n: usize,
    systematic: *const f64,
    c1: *const f64,
    c2: *const f64,
    order: *const usize,
    prior: *const f64,
    iterations: usize,
}

struct TurboOwned {
    fields: [Vec<f64>; 3],
    order: Vec<usize>,
    prior: Vec<f64>,
    work: TurboWorkspace,
}

struct TurboSnapshot {
    arrays: Vec<f64>,
    seconds: f64,
}

type Snapshot = Result<TurboSnapshot, i32>;
type WaveSender = std::sync::mpsc::Sender<Vec<bool>>;
type WaveReceiver = std::sync::mpsc::Receiver<(usize, Snapshot)>;

pub struct TurboScope {
    commands: Vec<WaveSender>,
    results: WaveReceiver,
    snapshots: Vec<std::collections::VecDeque<Snapshot>>,
    remaining: Vec<usize>,
    widths: Vec<usize>,
}

type ScopeCallback = unsafe extern "C" fn(*mut TurboScope) -> i32;
type AllowCallback = unsafe extern "C" fn(usize) -> i32;

/// Run independent streams on call-owned threads. The callback runs on the
/// caller, and every admitted wave joins before its next callback boundary.
///
/// # Safety
/// Requests and inputs must be readable for their declared lengths. The scope
/// pointer is valid only synchronously, on this callback's calling thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn p4turbo_scope_v1(
    abi: u32,
    requests: *const TurboRequest,
    count: usize,
    threads: usize,
    callback: Option<ScopeCallback>,
) -> i32 {
    if abi == 0 && requests.is_null() && count == 0 && callback.is_none() {
        return 1;
    }
    if abi != 1 {
        return -1;
    }
    if requests.is_null()
        || count == 0
        || count > 16
        || threads == 0
        || threads > 16
        || (requests as usize) % align_of::<TurboRequest>() != 0
        || count
            .checked_mul(size_of::<TurboRequest>())
            .and_then(|bytes| (requests as usize).checked_add(bytes))
            .is_none()
        || callback.is_none()
    {
        return -2;
    }
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        let mut jobs = Vec::with_capacity(count);
        let mut remaining = Vec::with_capacity(count);
        for request in slice::from_raw_parts(requests, count) {
            let n = request.n;
            if n == 0
                || request.iterations == 0
                || request.iterations > 8
                || n.checked_mul(6 * 8).is_none_or(|v| v > isize::MAX as usize)
            {
                return Err(-2);
            }
            for pointer in [
                request.systematic as usize,
                request.c1 as usize,
                request.c2 as usize,
                request.order as usize,
                request.prior as usize,
            ] {
                if pointer == 0
                    || pointer % align_of::<f64>() != 0
                    || pointer.checked_add(n * 8).is_none()
                {
                    return Err(-2);
                }
            }
            let fields = [request.systematic, request.c1, request.c2]
                .map(|p| slice::from_raw_parts(p, n).to_vec());
            let prior = slice::from_raw_parts(request.prior, n).to_vec();
            let order = slice::from_raw_parts(request.order, n).to_vec();
            let mut seen = vec![false; n];
            for &index in &order {
                if index >= n || seen[index] {
                    return Err(-2);
                }
                seen[index] = true;
            }
            if fields
                .iter()
                .flatten()
                .chain(&prior)
                .any(|x| !x.is_finite())
            {
                return Err(-4);
            }
            let work = TurboWorkspace::new(&fields[0], &order);
            remaining.push(request.iterations);
            jobs.push(TurboOwned {
                fields,
                prior,
                order,
                work,
            });
        }
        let workers = threads.min(count);
        let mut batches: Vec<Vec<_>> = (0..workers).map(|_| Vec::new()).collect();
        let (sender, results) = std::sync::mpsc::channel();
        let mut state = TurboScope {
            commands: Vec::new(),
            results,
            remaining,
            widths: jobs.iter().map(|j| j.prior.len()).collect(),
            snapshots: (0..count)
                .map(|_| std::collections::VecDeque::new())
                .collect(),
        };
        for (index, job) in jobs.into_iter().enumerate() {
            batches[index % workers].push((index, job));
        }
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for mut batch in batches {
                let (commands, receiver) = std::sync::mpsc::channel::<Vec<bool>>();
                state.commands.push(commands);
                let sender = sender.clone();
                handles.push(scope.spawn(move || {
                    while let Ok(active) = receiver.recv() {
                        for (index, job) in &mut batch {
                            if !active[*index] {
                                continue;
                            }
                            let result = catch_unwind(AssertUnwindSafe(|| {
                                let n = job.prior.len();
                                let mut arrays = vec![0.; 6 * n];
                                let started = std::time::Instant::now();
                                job.work.iteration(
                                    &job.fields[0],
                                    &job.fields[1],
                                    &job.fields[2],
                                    &job.order,
                                    &mut job.prior,
                                    true,
                                    |phase, posterior, prior| {
                                        let offset = match phase {
                                            1 => 0,
                                            2 => 2 * n,
                                            3 => 4 * n,
                                            _ => unreachable!(),
                                        };
                                        arrays[offset..offset + n].copy_from_slice(posterior);
                                        arrays[offset + n..offset + 2 * n].copy_from_slice(prior);
                                        true
                                    },
                                )?;
                                Ok(TurboSnapshot {
                                    arrays,
                                    seconds: started.elapsed().as_secs_f64(),
                                })
                            }));
                            let result = match result {
                                Ok(value) => value,
                                Err(_) => Err(-3),
                            };
                            if sender.send((*index, result)).is_err() {
                                return;
                            }
                        }
                    }
                }));
            }
            drop(sender);
            let code = callback.unwrap()(&mut state);
            state.commands.clear();
            for handle in handles {
                if handle.join().is_err() {
                    return Err(-3);
                }
            }
            if code == 0 { Ok(()) } else { Err(code) }
        })
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(code)) => code,
        Err(_) => -3,
    }
}

/// Retrieve a canonical snapshot, admitting any independent work on the caller.
/// Every admitted wave completes before returning, including on worker errors.
///
/// # Safety
/// State must be this thread's live scope pointer. Output and seconds must be
/// disjoint writable allocations. Callback must not recursively enter this scope.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn p4turbo_next_v1(
    state: *mut TurboScope,
    index: usize,
    output: *mut f64,
    length: usize,
    seconds: *mut f64,
    allow: Option<AllowCallback>,
) -> i32 {
    if state.is_null()
        || output.is_null()
        || seconds.is_null()
        || allow.is_none()
        || (state as usize) % align_of::<TurboScope>() != 0
        || (output as usize) % align_of::<f64>() != 0
        || (seconds as usize) % align_of::<f64>() != 0
    {
        return -2;
    }
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        let state = &mut *state;
        if index >= state.widths.len() || state.widths[index].checked_mul(6) != Some(length) {
            return -2;
        }
        if state.snapshots[index].is_empty() && state.remaining[index] > 0 {
            let active: Vec<_> = state
                .remaining
                .iter()
                .enumerate()
                .map(|(i, &left)| left > 0 && (i == index || allow.unwrap()(i) != 0))
                .collect();
            let count = active.iter().filter(|&&v| v).count();
            let started = std::time::Instant::now();
            for command in &state.commands {
                if command.send(active.clone()).is_err() {
                    return -3;
                }
            }
            for _ in 0..count {
                let Ok((i, result)) = state.results.recv() else {
                    return -3;
                };
                state.remaining[i] -= 1;
                if result.is_err() {
                    state.remaining[i] = 0;
                }
                state.snapshots[i].push_back(result);
            }
            let elapsed = started.elapsed().as_secs_f64();
            for (i, &admitted) in active.iter().enumerate() {
                if admitted {
                    if let Some(Ok(snapshot)) = state.snapshots[i].back_mut() {
                        snapshot.seconds = snapshot.seconds.max(elapsed);
                    }
                }
            }
        }
        match state.snapshots[index].pop_front() {
            Some(Ok(snapshot)) => {
                slice::from_raw_parts_mut(output, length).copy_from_slice(&snapshot.arrays);
                *seconds = snapshot.seconds;
                0
            }
            Some(Err(code)) => code,
            None => 1,
        }
    })) {
        Ok(code) => code,
        Err(_) => -3,
    }
}
