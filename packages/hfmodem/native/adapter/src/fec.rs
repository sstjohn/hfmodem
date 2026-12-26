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
