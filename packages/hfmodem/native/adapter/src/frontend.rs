// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::Complex;

pub(crate) fn buffer<T: Element>(obj: &Bound<'_, PyAny>, ndim: usize) -> PyResult<PyBuffer<T>> {
    let buf = PyBuffer::get(obj).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let prefix = buf.format().to_bytes().first().copied();
    let foreign_endian = match prefix {
        Some(b'>') | Some(b'!') => cfg!(target_endian = "little"),
        Some(b'<') => cfg!(target_endian = "big"),
        _ => false,
    };
    if foreign_endian || buf.dimensions() != ndim || !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "expected a C-contiguous buffer of the required rank",
        ));
    }
    Ok(buf)
}

pub(crate) fn overlap<A: Element, B: Element>(a: &PyBuffer<A>, b: &PyBuffer<B>) -> bool {
    let ap = a.buf_ptr() as usize;
    let bp = b.buf_ptr() as usize;
    a.len_bytes() != 0
        && b.len_bytes() != 0
        && ap < bp.saturating_add(b.len_bytes())
        && bp < ap.saturating_add(a.len_bytes())
}

fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

// SAFETY: callers validate format, alignment, rank and contiguity. Buffer
// exports live across detach; Python callers must not mutate inputs or access
// outputs during a call, as with NumPy's own GIL-free numerical loops.
pub(crate) unsafe fn input<T: Element>(buf: &PyBuffer<T>) -> &[T] {
    unsafe { buf.as_slice_ptr().unwrap().as_ref() }
}

pub(crate) unsafe fn output<T: Element>(buf: &PyBuffer<T>) -> &mut [T] {
    unsafe { buf.as_slice_ptr().unwrap().as_mut() }
}

use hfmodem_engine::frontend::{self, Magnitude};
fn magnitude(mode: &str) -> PyResult<Magnitude> {
    match mode {
        "hypot" => Ok(Magnitude::Hypot),
        "fused" => Ok(Magnitude::Fused),
        "plain" => Ok(Magnitude::Plain),
        _ => Err(invalid("unknown complex magnitude mode")),
    }
}

#[pyfunction]
pub fn sliding_magnitudes(
    py: Python<'_>,
    audio: &Bound<'_, PyAny>,
    n: usize,
    oscillators: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    mode: &str,
) -> PyResult<bool> {
    let audio = buffer::<f64>(audio, 1)?;
    let out = buffer::<f64>(out, 2)?;
    let oscillators = oscillators
        .try_iter()?
        .map(|x| buffer::<Complex>(&x?, 1))
        .collect::<PyResult<Vec<_>>>()?;
    let mode = magnitude(mode)?;
    if n == 0
        || n > audio.item_count()
        || out.readonly()
        || out.shape() != [oscillators.len(), audio.item_count() - n + 1]
        || oscillators.iter().any(|x| x.item_count() == 0)
    {
        return Err(invalid("inconsistent window, oscillator or output shape"));
    }
    if overlap(&audio, &out) || oscillators.iter().any(|x| overlap(x, &out)) {
        return Err(invalid("out must not overlap any input buffer"));
    }
    Ok(py.detach(|| {
        let audio = unsafe { input(&audio) };
        let oscillators: Vec<_> = oscillators
            .iter()
            .map(|x| crate::complex_slice(unsafe { input(x) }))
            .collect();
        frontend::sliding_magnitudes(audio, n, &oscillators, unsafe { output(&out) }, mode)
    }))
}

fn check_starts(starts: &[i64], len: usize, sps: usize, slots: usize) -> PyResult<()> {
    if sps == 0 || slots == 0 {
        return Err(invalid("stride and slot count must be positive"));
    }
    let span = (slots - 1)
        .checked_mul(sps)
        .ok_or_else(|| invalid("index overflow"))?;
    for &s in starts {
        if s < 0
            || usize::try_from(s)
                .ok()
                .and_then(|s| s.checked_add(span))
                .is_none_or(|end| end >= len)
        {
            return Err(invalid("candidate indices out of range"));
        }
    }
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn gather_frames(
    py: Python<'_>,
    mark: &Bound<'_, PyAny>,
    space: &Bound<'_, PyAny>,
    starts: &Bound<'_, PyAny>,
    sps: usize,
    nbytes: usize,
    skips: Vec<usize>,
    frames: &Bound<'_, PyAny>,
    ok: &Bound<'_, PyAny>,
    polynomial: u16,
    init: u16,
    xorout: u16,
    reflected: bool,
) -> PyResult<bool> {
    let mark = buffer::<f64>(mark, 1)?;
    let space = buffer::<f64>(space, 1)?;
    let starts = buffer::<i64>(starts, 1)?;
    let frames = buffer::<u8>(frames, 2)?;
    let ok = buffer::<u8>(ok, 3)?;
    let k = starts.item_count();
    if mark.shape() != space.shape()
        || nbytes < 2
        || skips.iter().any(|&s| s > nbytes - 2)
        || frames.shape() != [k, nbytes]
        || ok.shape() != [skips.len(), 2, k]
        || frames.readonly()
        || ok.readonly()
    {
        return Err(invalid("inconsistent frame, tone or CRC shapes"));
    }
    if overlap(&frames, &ok)
        || overlap(&frames, &mark)
        || overlap(&frames, &space)
        || overlap(&frames, &starts)
        || overlap(&ok, &mark)
        || overlap(&ok, &space)
        || overlap(&ok, &starts)
    {
        return Err(invalid("outputs must not overlap inputs or each other"));
    }
    check_starts(
        unsafe { input(&starts) },
        mark.item_count(),
        sps,
        nbytes
            .checked_mul(8)
            .ok_or_else(|| invalid("frame width overflow"))?,
    )?;
    Ok(py.detach(|| {
        let mark = unsafe { input(&mark) };
        let space = unsafe { input(&space) };
        let starts = unsafe { input(&starts) };
        let frames = unsafe { output(&frames) };
        let ok = unsafe { output(&ok) };
        frontend::gather_frames(
            mark, space, starts, sps, nbytes, &skips, frames, ok, polynomial, init, xorout,
            reflected,
        )
    }))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn eye_argmax(
    py: Python<'_>,
    mark: &Bound<'_, PyAny>,
    space: &Bound<'_, PyAny>,
    env: &Bound<'_, PyAny>,
    starts: &Bound<'_, PyAny>,
    sps: usize,
    nbits: usize,
    tail: usize,
) -> PyResult<(bool, usize)> {
    let mark = buffer::<f64>(mark, 1)?;
    let space = buffer::<f64>(space, 1)?;
    let env = buffer::<f64>(env, 1)?;
    let starts = buffer::<i64>(starts, 1)?;
    if mark.shape() != space.shape() || mark.shape() != env.shape() || starts.item_count() == 0 {
        return Err(invalid("inconsistent tone shapes or empty candidates"));
    }
    check_starts(
        unsafe { input(&starts) },
        mark.item_count(),
        sps,
        nbits
            .checked_add(tail)
            .ok_or_else(|| invalid("slot count overflow"))?,
    )?;
    Ok(py.detach(|| {
        let mark = unsafe { input(&mark) };
        let space = unsafe { input(&space) };
        let env = unsafe { input(&env) };
        frontend::eye_argmax(
            mark,
            space,
            env,
            unsafe { input(&starts) },
            sps,
            nbits,
            tail,
        )
    }))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn slice_eyes(
    py: Python<'_>,
    audio: &Bound<'_, PyAny>,
    bounds: &Bound<'_, PyAny>,
    n: usize,
    oscillators: &Bound<'_, PyAny>,
    nbits: usize,
    tail: usize,
    bits: &Bound<'_, PyAny>,
    mode: &str,
) -> PyResult<bool> {
    let audio = buffer::<f64>(audio, 1)?;
    let bounds = buffer::<i64>(bounds, 2)?;
    let bits = buffer::<u8>(bits, 2)?;
    let oscillators = oscillators
        .try_iter()?
        .map(|x| buffer::<Complex>(&x?, 1))
        .collect::<PyResult<Vec<_>>>()?;
    let mode = magnitude(mode)?;
    if n == 0
        || nbits == 0
        || bounds.shape()[1] != 2
        || oscillators.len() != 2
        || oscillators.iter().any(|x| x.item_count() == 0)
        || bits.shape() != [bounds.shape()[0], nbits]
        || bits.readonly()
    {
        return Err(invalid("inconsistent slice, tone or bit shapes"));
    }
    if overlap(&bits, &audio)
        || overlap(&bits, &bounds)
        || oscillators.iter().any(|x| overlap(&bits, x))
    {
        return Err(invalid("bits must not overlap any input buffer"));
    }
    let pad = tail
        .checked_mul(n)
        .ok_or_else(|| invalid("padding overflow"))?;
    let minimum = nbits
        .checked_mul(n)
        .ok_or_else(|| invalid("bit span overflow"))?;
    for pair in unsafe { input(&bounds) }.chunks_exact(2) {
        if pair[0] < 0
            || pair[1] < pair[0]
            || pair[1] as u64 > audio.item_count() as u64
            || ((pair[1] - pair[0]) as u64) < minimum as u64
        {
            return Err(invalid("slice bounds out of range or too short"));
        }
        ((pair[1] - pair[0]) as usize)
            .checked_add(pad)
            .ok_or_else(|| invalid("padded slice overflow"))?;
    }
    Ok(py.detach(|| {
        let audio = unsafe { input(&audio) };
        let oscillators: Vec<_> = oscillators
            .iter()
            .map(|x| crate::complex_slice(unsafe { input(x) }))
            .collect();
        frontend::slice_eyes(
            audio,
            unsafe { input(&bounds) },
            n,
            &oscillators,
            nbits,
            tail,
            unsafe { output(&bits) },
            mode,
        )
    }))
}
