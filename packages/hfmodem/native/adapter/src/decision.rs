// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use hfmodem_engine::receive::p1_decision::{Proposal, expected};
use hfmodem_engine::receive::p1_memory::{self, Combined, Lane, Memory, Softs};
use hfmodem_engine::receive::p1_packet::{Bytes, packet_payload};
use hfmodem_engine::receive::p1_tones::Arithmetic;

use super::receive::RxOwnedBuffer;

static IDS: AtomicU64 = AtomicU64::new(1);
fn id() -> PyResult<u64> {
    match IDS.fetch_add(1, Ordering::Relaxed) {
        u64::MAX => Err(invalid("identity overflow")),
        id => Ok(id),
    }
}
fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

#[pyclass(module = "hfmodem.core._dsp")]
struct RxP1Memory {
    state: Memory,
    owner: u64,
    generation: u64,
}

#[pyclass(module = "hfmodem.core._dsp")]
struct RxP1Transaction {
    proposal: Proposal,
    owner: u64,
    #[pyo3(get)]
    transaction_id: u64,
    #[pyo3(get)]
    generation: u64,
    #[pyo3(get)]
    committed: bool,
    native_ns: u64,
}

#[pymethods]
impl RxP1Memory {
    #[new]
    fn new() -> PyResult<Self> {
        Ok(Self {
            state: Memory::default(),
            owner: id()?,
            generation: 0,
        })
    }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        state_record(py, &self.state, self.generation)
    }

    fn clear(&mut self) -> PyResult<()> {
        let next = self
            .generation
            .checked_add(1)
            .ok_or_else(|| invalid("generation overflow"))?;
        self.state.clear();
        self.generation = next;
        Ok(())
    }

    fn propose(&self, py: Python<'_>, owned: &RxOwnedBuffer) -> PyResult<RxP1Transaction> {
        let (samples, _, arithmetic_id) = owned.packet_input();
        let arithmetic = Arithmetic::from_id(arithmetic_id).map_err(invalid)?;
        let begin = std::time::Instant::now();
        let proposal = py
            .detach(|| expected(&self.state, samples, arithmetic))
            .map_err(invalid)?;
        Ok(RxP1Transaction {
            proposal,
            owner: self.owner,
            transaction_id: id()?,
            generation: self.generation,
            committed: false,
            native_ns: begin.elapsed().as_nanos() as u64,
        })
    }

    fn propose_add(
        &self,
        py: Python<'_>,
        softs: Vec<f64>,
        baud: usize,
    ) -> PyResult<RxP1Transaction> {
        let begin = std::time::Instant::now();
        let mut state = self.state.clone();
        let softs = p1_memory::Values::from(softs);
        let addition = py.detach(|| state.add(softs, baud)).map_err(invalid)?;
        Ok(RxP1Transaction {
            proposal: Proposal {
                state,
                softs: Default::default(),
                additions: [addition].into_iter().collect(),
                ordinary: None,
            },
            owner: self.owner,
            transaction_id: id()?,
            generation: self.generation,
            committed: false,
            native_ns: begin.elapsed().as_nanos() as u64,
        })
    }

    fn commit(&mut self, transaction: &mut RxP1Transaction) -> PyResult<()> {
        if transaction.committed {
            return Err(invalid("transaction already committed"));
        }
        if transaction.owner != self.owner {
            return Err(invalid("transaction belongs to another memory"));
        }
        if transaction.generation != self.generation {
            return Err(invalid("stale memory generation"));
        }
        let next = self
            .generation
            .checked_add(1)
            .ok_or_else(|| invalid("generation overflow"))?;
        self.state = transaction.proposal.state.clone();
        self.generation = next;
        transaction.committed = true;
        Ok(())
    }
}

#[pymethods]
impl RxP1Transaction {
    fn record<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("stage", "RX_STAGE:p1.decision:v1")?;
        out.set_item("backend", "native-p1-v1")?;
        out.set_item("transaction_id", self.transaction_id)?;
        out.set_item("generation", self.generation)?;
        out.set_item("committed", self.committed)?;
        out.set_item("native_ns", self.native_ns)?;
        out.set_item(
            "state",
            state_record(py, &self.proposal.state, self.generation + 1)?,
        )?;
        let softs = PyList::empty(py);
        for s in &self.proposal.softs {
            softs.append(soft_record(py, s)?)?;
        }
        out.set_item("demod", softs)?;
        let combine = PyList::empty(py);
        let operations = PyList::empty(py);
        for a in &self.proposal.additions {
            let item = PyDict::new(py);
            item.set_item("stage", "RX_STAGE:p1.combine:v1")?;
            item.set_item("baud", a.baud)?;
            item.set_item("copy_id", a.copy.id)?;
            item.set_item("alignment", a.copy.shift)?;
            item.set_item("sign", if a.copy.flipped { -1 } else { 1 })?;
            item.set_item("correlations", a.correlations.as_slice())?;
            item.set_item("lane", lane_record(py, &a.lane)?)?;
            let trials = PyList::empty(py);
            for t in &a.trials {
                let trial = PyDict::new(py);
                trial.set_item("stage", "RX_STAGE:p1.fec_crc:v1")?;
                trial.set_item("origin", t.origin)?;
                trial.set_item("invert", t.invert)?;
                trial.set_item("frame", PyBytes::new(py, &t.row))?;
                trial.set_item("crc", t.crc)?;
                trials.append(trial)?;
            }
            item.set_item("trials", trials)?;
            combine.append(item)?;
            operations.append(("append", Some(a.baud), Some(a.copy.id)))?;
            if let Some(evicted) = a.evicted {
                operations.append(("eviction", Some(a.baud), Some(evicted)))?;
            }
            if a.selected.is_some() {
                operations.append(("clear", None::<usize>, None::<u64>))?;
            }
        }
        out.set_item("combine", combine)?;
        if let Some(p) = &self.proposal.ordinary {
            operations.append(("clear", None::<usize>, None::<u64>))?;
            out.set_item(
                "selected",
                packet_record(
                    py,
                    &p.payload,
                    &p.key.2,
                    p.status,
                    p.header,
                    p.baud,
                    p.invert,
                    p.breakin,
                    Some(p.start),
                    None,
                )?,
            )?;
            out.set_item("tag", "ordinary")?;
        } else if let Some(p) = self
            .proposal
            .additions
            .last()
            .and_then(|a| a.selected.as_ref())
        {
            out.set_item("selected", combined_record(py, p)?)?;
            out.set_item("tag", "combined")?;
        } else {
            out.set_item("selected", py.None())?;
            out.set_item("tag", py.None())?;
        }
        out.set_item("operations", operations)?;
        Ok(out)
    }
}

fn lane_record<'py>(py: Python<'py>, lane: &Lane) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("flipped", lane.flipped)?;
    let copies = PyList::empty(py);
    for c in &lane.copies {
        let copy = PyDict::new(py);
        copy.set_item("id", c.id)?;
        copy.set_item("alignment", c.shift)?;
        copy.set_item("sign", if c.flipped { -1 } else { 1 })?;
        copy.set_item("softs", c.values.as_slice())?;
        copies.append(copy)?;
    }
    out.set_item("copies", copies)?;
    out.set_item("sum", lane.sum().as_slice())?;
    Ok(out)
}

fn state_record<'py>(
    py: Python<'py>,
    state: &Memory,
    generation: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("generation", generation)?;
    for baud in [100, 200] {
        if !state.lanes[baud / 100 - 1].copies.is_empty() {
            out.set_item(baud, lane_record(py, &state.lanes[baud / 100 - 1])?)?;
        }
    }
    Ok(out)
}

fn soft_record<'py>(py: Python<'py>, softs: &Softs) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("stage", "RX_STAGE:p1.demod_softs:v1")?;
    out.set_item("baud", softs.baud)?;
    out.set_item("onsets", softs.onsets.as_slice())?;
    out.set_item("starts", softs.starts.as_slice())?;
    out.set_item("scores", softs.scores.as_slice())?;
    out.set_item("best", softs.best)?;
    out.set_item("softs", softs.values.as_slice())?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn packet_record<'py>(
    py: Python<'py>,
    payload: &[u8],
    field: &[u8],
    status: u8,
    header: u8,
    baud: usize,
    invert: bool,
    breakin: bool,
    start: Option<usize>,
    origin: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("payload", PyBytes::new(py, payload))?;
    out.set_item("field", PyBytes::new(py, field))?;
    out.set_item("status", status)?;
    out.set_item("header", header)?;
    out.set_item("baud", baud)?;
    out.set_item("inverted", invert)?;
    out.set_item("breakin", breakin)?;
    out.set_item("start", start)?;
    out.set_item("origin", origin)?;
    Ok(out)
}

fn combined_record<'py>(py: Python<'py>, p: &Combined) -> PyResult<Bound<'py, PyDict>> {
    let status = p.row[p.row.len() - 3];
    let field = Bytes::try_from(&p.row[1..p.row.len() - 3])
        .map_err(|_| invalid("packet field exceeds its capacity"))?;
    packet_record(
        py,
        &packet_payload(field.clone(), status),
        &field,
        status,
        p.row[0],
        p.baud,
        p.invert,
        false,
        None,
        Some(p.origin),
    )
}

#[pyfunction]
fn rx_p1_packet_softs<'py>(
    py: Python<'py>,
    owned: &RxOwnedBuffer,
    baud: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (samples, _, arithmetic_id) = owned.packet_input();
    let arithmetic = Arithmetic::from_id(arithmetic_id).map_err(invalid)?;
    let softs = py
        .detach(|| p1_memory::packet_softs(samples, baud, arithmetic))
        .map_err(invalid)?;
    soft_record(py, &softs)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RxP1Memory>()?;
    m.add_class::<RxP1Transaction>()?;
    m.add_function(wrap_pyfunction!(rx_p1_packet_softs, m)?)
}
