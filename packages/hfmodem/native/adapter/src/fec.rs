// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use crate::frontend::{buffer, input, output, overlap};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Inputs and output must remain private and untouched by other threads until return.
#[pyfunction]
pub fn viterbi(
    py: Python<'_>,
    soft: &Bound<'_, PyAny>,
    branch: &Bound<'_, PyAny>,
    pinned: bool,
    bits: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let soft = buffer::<f64>(soft, 1)?;
    let branch = buffer::<u8>(branch, 2)?;
    let bits = buffer::<u8>(bits, 1)?;
    if !hfmodem_engine::fec::supported(branch.shape()[0])
        || branch.shape()[1] != 2
        || soft.item_count() != 2 * bits.item_count()
        || bits.readonly()
        || overlap(&bits, &soft)
        || overlap(&bits, &branch)
    {
        return Err(PyValueError::new_err(
            "inconsistent trellis shapes or writable output",
        ));
    }
    py.detach(|| {
        // SAFETY: validated exports retain contiguous buffers across detach;
        // the writable output cannot alias any input.
        unsafe {
            let branch: Vec<[u8; 2]> = input(&branch)
                .chunks_exact(2)
                .map(|pair| [pair[0], pair[1]])
                .collect();
            hfmodem_engine::fec::viterbi(input(&soft), &branch, pinned, output(&bits));
        }
    });
    Ok(())
}

/// Inputs and output must remain private and untouched by other threads until return.
#[pyfunction]
pub fn log_map(
    py: Python<'_>,
    half: &Bound<'_, PyAny>,
    parity: &Bound<'_, PyAny>,
    extrinsic: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let half = buffer::<f64>(half, 1)?;
    let parity = buffer::<f64>(parity, 1)?;
    let extrinsic = buffer::<f64>(extrinsic, 1)?;
    if half.item_count() != parity.item_count()
        || extrinsic.item_count() + 3 != half.item_count()
        || extrinsic.readonly()
        || overlap(&extrinsic, &half)
        || overlap(&extrinsic, &parity)
    {
        return Err(PyValueError::new_err(
            "inconsistent trellis lengths or writable output",
        ));
    }
    py.detach(|| {
        // SAFETY: validated exports retain contiguous buffers across detach;
        // the writable output cannot alias any input.
        unsafe { hfmodem_engine::fec::log_map(input(&half), input(&parity), output(&extrinsic)) }
    });
    Ok(())
}

#[pyfunction]
pub fn polar_list<'py>(
    py: Python<'py>,
    soft: &Bound<'py, PyAny>,
    frozen: &[u8],
    limit: usize,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let soft = buffer::<f32>(soft, 1)?;
    let n = soft.item_count();
    if !n.is_power_of_two() || n > 32768 || n != frozen.len() || !(1..=32).contains(&limit) {
        return Err(PyValueError::new_err("invalid polar block or list size"));
    }
    let llr = soft.to_vec(py)?;
    let words = py.detach(|| hfmodem_engine::polar::decode(&llr, frozen, limit));
    Ok(pyo3::types::PyBytes::new(py, &words))
}
