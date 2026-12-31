// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::prelude::*;
use std::ffi::CStr;

mod audio;
mod decision;
mod fec;
mod frontend;
mod p3;
mod receive;

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct Complex([f64; 2]);

const _: () = assert!(std::mem::size_of::<Complex>() == std::mem::size_of::<[f64; 2]>());

fn complex_slice(values: &[Complex]) -> &[[f64; 2]] {
    // SAFETY: Complex is a repr(C) wrapper of [f64; 2] with equal size and at least its alignment.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
}

fn complex_slice_mut(values: &mut [Complex]) -> &mut [[f64; 2]] {
    // SAFETY: Complex is a repr(C) wrapper of [f64; 2] with equal size and at least its alignment.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), values.len()) }
}

// SAFETY: complex128 is two native doubles, with every bit pattern valid.
unsafe impl Element for Complex {
    fn is_compatible_format(format: &CStr) -> bool {
        matches!(format.to_bytes(), b"Zd" | b"@Zd" | b"=Zd")
            || (cfg!(target_endian = "little") && format.to_bytes() == b"<Zd")
    }
}

fn buffer(obj: &Bound<'_, PyAny>, ndim: usize) -> PyResult<PyBuffer<Complex>> {
    let buf = PyBuffer::get(obj)?;
    if buf.dimensions() != ndim || !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "expected a C-contiguous buffer of the required rank",
        ));
    }
    Ok(buf)
}

fn indices(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    obj.try_iter()?.map(|item| item?.extract()).collect()
}

fn residues(obj: &Bound<'_, PyAny>, nfft: usize) -> PyResult<Vec<usize>> {
    let n = i64::try_from(nfft)?;
    obj.try_iter()?
        .map(|item| Ok(item?.extract::<i64>()?.rem_euclid(n) as usize))
        .collect()
}

fn overlaps(left: &PyBuffer<Complex>, right: &PyBuffer<Complex>) -> bool {
    let a = left.buf_ptr() as usize;
    let b = right.buf_ptr() as usize;
    left.len_bytes() != 0
        && right.len_bytes() != 0
        && a < b.saturating_add(right.len_bytes())
        && b < a.saturating_add(left.len_bytes())
}

#[allow(clippy::too_many_arguments)]
fn validated_fold(
    py: Python<'_>,
    spectra: &Bound<'_, PyAny>,
    picks: &Bound<'_, PyAny>,
    shifts: &Bound<'_, PyAny>,
    tones: &Bound<'_, PyAny>,
    weight: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    fused: bool,
) -> PyResult<bool> {
    let weight = buffer(weight, 2)?;
    let out = buffer(out, 3)?;
    let width = weight.shape()[1];
    let nfft = width
        .checked_mul(10)
        .ok_or_else(|| PyValueError::new_err("width overflow"))?;
    if weight.shape()[0] != 10 || width == 0 || out.readonly() {
        return Err(PyValueError::new_err(
            "weight must have shape (10, width > 0); out must be writable",
        ));
    }
    let spectra = spectra
        .try_iter()?
        .map(|s| buffer(&s?, 1))
        .collect::<PyResult<Vec<_>>>()?;
    let picks = indices(picks)?;
    let shifts = residues(shifts, nfft)?;
    let tones = residues(tones, nfft)?;
    if picks.len() != shifts.len()
        || out.shape() != [tones.len(), picks.len(), width]
        || picks.iter().any(|&p| p >= spectra.len())
        || spectra.iter().any(|s| s.shape() != [nfft])
    {
        return Err(PyValueError::new_err(
            "inconsistent shapes, lengths or spectrum picks",
        ));
    }
    if overlaps(&out, &weight) || spectra.iter().any(|s| overlaps(&out, s)) {
        return Err(PyValueError::new_err(
            "out must not overlap any input buffer",
        ));
    }
    Ok(py.detach(|| {
        // SAFETY: validation proved format, alignment, shape, contiguity and no
        // output/input overlap. Exports keep storage alive throughout detach.
        // As with NumPy's own GIL-free loops, callers must not mutate inputs or
        // touch out from another thread during the call; the only caller,
        // grid_fold, passes buffers private to one `_grid`.
        let (weight, out, spectra) = unsafe {
            (
                complex_slice(weight.as_slice_ptr().unwrap().as_ref()),
                complex_slice_mut(out.as_slice_ptr().unwrap().as_mut()),
                spectra
                    .iter()
                    .map(|s| complex_slice(s.as_slice_ptr().unwrap().as_ref()))
                    .collect::<Vec<&[[f64; 2]]>>(),
            )
        };
        hfmodem_engine::fold_grid(&spectra, &picks, &shifts, &tones, weight, out, width, fused)
    }))
}

/// Fold a complete grid into out; true when every result is finite.
/// Do not mutate inputs or access out until return.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn fold_grid(
    py: Python<'_>,
    spectra: &Bound<'_, PyAny>,
    picks: &Bound<'_, PyAny>,
    shifts: &Bound<'_, PyAny>,
    tones: &Bound<'_, PyAny>,
    weight: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    fused: bool,
) -> PyResult<bool> {
    validated_fold(py, spectra, picks, shifts, tones, weight, out, fused).map_err(|err| {
        if err.is_instance_of::<PyBufferError>(py) || err.is_instance_of::<PyValueError>(py) {
            err
        } else {
            PyValueError::new_err(err.to_string())
        }
    })
}

#[pymodule]
fn _dsp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fold_grid, m)?)?;
    m.add_function(wrap_pyfunction!(frontend::sliding_magnitudes, m)?)?;
    m.add_function(wrap_pyfunction!(frontend::gather_frames, m)?)?;
    m.add_function(wrap_pyfunction!(frontend::eye_argmax, m)?)?;
    m.add_function(wrap_pyfunction!(frontend::slice_eyes, m)?)?;
    m.add_function(wrap_pyfunction!(fec::viterbi, m)?)?;
    m.add_function(wrap_pyfunction!(fec::polar_list, m)?)?;
    m.add_function(wrap_pyfunction!(fec::log_map, m)?)?;
    m.add_function(wrap_pyfunction!(p3::p3_sampled, m)?)?;
    m.add_function(wrap_pyfunction!(p3::p3_mix_correction, m)?)?;
    m.add_function(wrap_pyfunction!(p3::p3_header_scores, m)?)?;
    receive::register(m)?;
    audio::register(m)?;
    decision::register(m)
}
