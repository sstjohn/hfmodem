// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use crate::frontend::{buffer, input, output, overlap};
use crate::{Complex, complex_slice, complex_slice_mut};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

/// Inputs and output must remain private and untouched by other threads until return.
#[pyfunction]
pub fn p3_mix_correction(
    py: Python<'_>,
    audio: &Bound<'_, PyAny>,
    quadrature: &Bound<'_, PyAny>,
    turn: &Bound<'_, PyAny>,
    blocks: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let audio = buffer::<f64>(audio, 1)?;
    let quadrature = buffer::<f64>(quadrature, 1)?;
    let turn = buffer::<Complex>(turn, 1)?;
    let blocks = buffer::<Complex>(blocks, 1)?;
    let out = buffer::<f64>(out, 1)?;
    let n = audio.item_count();
    if turn.item_count() == 0
        || quadrature.item_count() != n
        || out.item_count() != n
        || blocks.item_count() != n.div_ceil(turn.item_count())
        || out.readonly()
    {
        return Err(invalid("inconsistent correction shapes or writable output"));
    }
    if overlap(&out, &audio)
        || overlap(&out, &quadrature)
        || overlap(&out, &turn)
        || overlap(&out, &blocks)
    {
        return Err(invalid("out must not overlap inputs"));
    }
    py.detach(|| {
        // SAFETY: validated exports retain contiguous buffers across detach;
        // the writable output cannot alias any input.
        unsafe {
            hfmodem_engine::p3::mix_correction(
                input(&audio),
                input(&quadrature),
                complex_slice(input(&turn)),
                complex_slice(input(&blocks)),
                output(&out),
            );
        }
    });
    Ok(())
}

fn run_sampled<T: Element + hfmodem_engine::p3::Sample + Sync>(
    py: Python<'_>,
    audio: PyBuffer<T>,
    indices: PyBuffer<i64>,
    pulse: PyBuffer<f64>,
    carriers: PyBuffer<Complex>,
    origin: i64,
    out: PyBuffer<Complex>,
) -> PyResult<()> {
    let m = pulse.item_count();
    let extent = audio
        .item_count()
        .checked_add(m)
        .and_then(|n| n.checked_sub(1))
        .filter(|&n| n <= i64::MAX as usize)
        .ok_or_else(|| invalid("extent overflow"))?;
    m.checked_mul(carriers.shape()[1])
        .filter(|&n| n <= isize::MAX as usize / std::mem::size_of::<Complex>())
        .ok_or_else(|| invalid("FIR workspace overflow"))?;
    let ix = unsafe { input(&indices) };
    if m == 0
        || carriers.shape()[0] == 0
        || carriers.shape()[1] == 0
        || carriers.shape()[0] > i64::MAX as usize
        || out.shape() != [ix.len(), carriers.shape()[1]]
        || out.readonly()
        || ix.iter().any(|&n| n < 0 || n as usize >= extent)
        || ix.windows(2).any(|v| v[0] >= v[1])
    {
        return Err(invalid("inconsistent shapes, indices or writable output"));
    }
    if overlap(&out, &audio)
        || overlap(&out, &indices)
        || overlap(&out, &pulse)
        || overlap(&out, &carriers)
    {
        return Err(invalid("out must not overlap inputs"));
    }
    py.detach(|| {
        // SAFETY: buffer validation establishes aligned contiguous storage, exports
        // retain it during detach, and outputs do not alias any input.
        unsafe {
            hfmodem_engine::p3::sampled(
                input(&audio),
                input(&indices),
                input(&pulse),
                complex_slice(input(&carriers)),
                carriers.shape()[0],
                origin,
                complex_slice_mut(output(&out)),
            );
        }
    });
    Ok(())
}

/// Inputs and output must remain private and untouched by other threads until return.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn p3_sampled(
    py: Python<'_>,
    audio: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    pulse: &Bound<'_, PyAny>,
    carriers: &Bound<'_, PyAny>,
    origin: i64,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let indices = buffer::<i64>(indices, 1)?;
    let pulse = buffer::<f64>(pulse, 1)?;
    let carriers = buffer::<Complex>(carriers, 2)?;
    let out = buffer::<Complex>(out, 2)?;
    if let Ok(audio) = buffer::<f64>(audio, 1) {
        run_sampled(py, audio, indices, pulse, carriers, origin, out)
    } else {
        run_sampled(
            py,
            buffer::<f32>(audio, 1)?,
            indices,
            pulse,
            carriers,
            origin,
            out,
        )
    }
}

/// Inputs and outputs must be private to the calling thread until return.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn p3_header_scores(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    combs: &Bound<'_, PyAny>,
    orders: &Bound<'_, PyAny>,
    constants: &Bound<'_, PyAny>,
    variables: &Bound<'_, PyAny>,
    variable_only: bool,
    out: &Bound<'_, PyAny>,
    discrete: &Bound<'_, PyAny>,
    uncertain: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let values = buffer::<Complex>(values, 3)?;
    let combs = buffer::<u8>(combs, 2)?;
    let orders = buffer::<i64>(orders, 2)?;
    let constants = buffer::<Complex>(constants, 2)?;
    let variables = buffer::<Complex>(variables, 2)?;
    let out = buffer::<f64>(out, 2)?;
    let discrete = buffer::<i64>(discrete, 2)?;
    let uncertain = buffer::<u8>(uncertain, 1)?;
    let n = values.shape()[0];
    let units = values.shape()[1];
    if units == 0
        || values.shape()[2] != 9
        || combs.shape()[1] != units
        || orders.shape()[1] != 2
        || orders.shape()[0] % 2 != 0
        || constants.shape() != [16, 8]
        || variables.shape() != [16, 16]
        || out.shape() != [n, 2]
        || discrete.shape() != [n, 2]
        || uncertain.shape() != [n]
        || out.readonly()
        || discrete.readonly()
        || uncertain.readonly()
        || unsafe { input(&orders) }
            .iter()
            .any(|&i| i < 0 || i as usize >= units)
    {
        return Err(invalid(
            "inconsistent header score shapes, orders or outputs",
        ));
    }
    macro_rules! check_alias {
        ($dest:expr) => {
            if overlap($dest, &values)
                || overlap($dest, &combs)
                || overlap($dest, &orders)
                || overlap($dest, &constants)
                || overlap($dest, &variables)
            {
                return Err(invalid("outputs must not overlap inputs"));
            }
        };
    }
    check_alias!(&out);
    check_alias!(&discrete);
    check_alias!(&uncertain);
    if overlap(&out, &discrete) || overlap(&out, &uncertain) || overlap(&discrete, &uncertain) {
        return Err(invalid("outputs must not overlap"));
    }
    py.detach(|| {
        // SAFETY: validated buffer exports retain private aligned storage through detach.
        unsafe {
            hfmodem_engine::p3::header_scores(
                complex_slice(input(&values)),
                units,
                input(&combs),
                input(&orders),
                complex_slice(input(&constants)),
                complex_slice(input(&variables)),
                variable_only,
                output(&out),
                output(&discrete),
                output(&uncertain),
            );
        }
    });
    Ok(())
}
