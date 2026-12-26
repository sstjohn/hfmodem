// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use hfmodem_engine::receive::coordinates::Frequency;
use hfmodem_engine::receive::identity;
use hfmodem_engine::receive::p1_control;
use hfmodem_engine::receive::p1_grid::{self, Config};
use hfmodem_engine::receive::p1_hann::{self, HannBank};
use hfmodem_engine::receive::p1_tones::{self, Arithmetic, ToneBank};

const MAX_BYTES: usize = 64 * 1024 * 1024;

fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

fn byte_length(length: usize) -> PyResult<usize> {
    let bytes = length
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| invalid("sample byte length overflow"))?;
    if bytes > MAX_BYTES {
        return Err(invalid("owned buffer exceeds 64 MiB limit"));
    }
    Ok(bytes)
}

fn read_range(offset: usize, length: usize, available: usize) -> PyResult<std::ops::Range<usize>> {
    let end = offset
        .checked_add(length)
        .ok_or_else(|| invalid("read range overflow"))?;
    if end > available {
        return Err(invalid("read outside owned support"));
    }
    Ok(offset..end)
}

#[pyclass(frozen, module = "hfmodem.core._dsp")]
pub struct RxOwnedBuffer {
    samples: Vec<f32>,
    #[pyo3(get)]
    start: i64,
    #[pyo3(get)]
    arithmetic_id: String,
}

impl RxOwnedBuffer {
    pub(super) fn packet_input(&self) -> (&[f32], i64, &str) {
        (&self.samples, self.start, &self.arithmetic_id)
    }
}

#[pymethods]
impl RxOwnedBuffer {
    #[new]
    pub(super) fn new(
        audio: &Bound<'_, PyAny>,
        length: usize,
        start: i64,
        arithmetic_id: &str,
    ) -> PyResult<Self> {
        identity::validate(arithmetic_id).map_err(invalid)?;
        let bytes = byte_length(length)?;
        start
            .checked_add(i64::try_from(length).map_err(|_| invalid("sample length overflow"))?)
            .ok_or_else(|| invalid("absolute support overflow"))?;
        let buffer = PyBuffer::<f32>::get(audio).map_err(|e| invalid(&e.to_string()))?;
        let format = buffer.format().to_bytes();
        let native_format = matches!(format, b"f" | b"@f" | b"=f")
            || (cfg!(target_endian = "little") && format == b"<f")
            || (cfg!(target_endian = "big") && matches!(format, b">f" | b"!f"));
        if !native_format || buffer.item_size() != size_of::<f32>() {
            return Err(invalid("expected native-endian f32 format"));
        }
        if buffer.dimensions() != 1
            || !buffer.is_c_contiguous()
            || buffer.shape() != [length]
            || buffer.len_bytes() != bytes
        {
            return Err(invalid(
                "expected C-contiguous samples with shape (length,)",
            ));
        }
        if buffer.buf_ptr() as usize % align_of::<f32>() != 0 {
            return Err(invalid("unaligned f32 samples"));
        }
        let samples = buffer.to_vec(audio.py())?;
        if samples.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite samples"));
        }
        Ok(Self {
            samples,
            start,
            arithmetic_id: arithmetic_id.to_owned(),
        })
    }

    fn __len__(&self) -> usize {
        self.samples.len()
    }

    fn identity<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        rx_arithmetic_identity(py, &self.arithmetic_id)
    }

    fn read<'py>(
        &self,
        py: Python<'py>,
        offset: usize,
        length: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let range = read_range(offset, length, self.samples.len())?;
        let mut bytes = Vec::with_capacity(byte_length(length)?);
        for sample in &self.samples[range] {
            bytes.extend_from_slice(&sample.to_ne_bytes());
        }
        Ok(PyBytes::new(py, &bytes))
    }

    fn cs_control<'py>(
        &self,
        py: Python<'py>,
        t0: f64,
        mode: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.start != 0 {
            return Err(invalid("P1 control requires relative audio"));
        }
        let arithmetic = Arithmetic::from_id(&self.arithmetic_id).map_err(invalid)?;
        let begin = std::time::Instant::now();
        let c = py
            .detach(|| p1_control::read(&self.samples, t0, mode, arithmetic))
            .map_err(invalid)?;
        let native_ns = begin.elapsed().as_nanos() as u64;
        let record = PyDict::new(py);
        record.set_item("stages", p1_control::STAGES)?;
        record.set_item("sort", p1_control::SORT)?;
        record.set_item("backend", "native-p1-v1")?;
        record.set_item("support", (0, self.samples.len()))?;
        record.set_item("arithmetic_id", &self.arithmetic_id)?;
        record.set_item("cs", c.cs)?;
        record.set_item("source", c.source)?;
        record.set_item("native_ns", native_ns)?;
        let passes = PyList::empty(py);
        for p in c.passes.into_vec() {
            let row = PyDict::new(py);
            row.set_item("kind", p.kind)?;
            row.set_item("bounds", p.bounds)?;
            row.set_item("padding", p.padding)?;
            row.set_item("eligibility", p.eligibility.into_vec())?;
            row.set_item(
                "ranked_starts",
                p.ranked
                    .iter()
                    .map(|&j| if p.kind == "head" { j } else { p.starts[j] })
                    .collect::<Vec<_>>(),
            )?;
            row.set_item("starts", p.starts.into_vec())?;
            row.set_item("scores", f64_bytes(py, &p.scores))?;
            row.set_item("ranked", p.ranked.into_vec())?;
            row.set_item("origin", p.origin)?;
            row.set_item("selected", p.selected)?;
            let attempts = PyList::empty(py);
            for a in p.attempts.into_vec() {
                let r = PyDict::new(py);
                r.set_item("start", a.start)?;
                r.set_item("parent", a.parent)?;
                r.set_item("role", a.role)?;
                r.set_item("differences", a.differences)?;
                r.set_item("bit_margins", a.bit_margins)?;
                r.set_item("bits", a.bits)?;
                r.set_item("split", a.split)?;
                r.set_item("eye", a.eye)?;
                r.set_item("alias", a.alias)?;
                r.set_item("cs", a.cs)?;
                r.set_item("unassigned", a.cs.is_some_and(|got| got.0 >= 4))?;
                r.set_item("reason", a.reason)?;
                attempts.append(r)?;
            }
            row.set_item("attempts", attempts)?;
            passes.append(row)?;
        }
        record.set_item("passes", passes)?;
        Ok(record)
    }

    #[pyo3(signature = (positions, duration, baud, frequencies, threshold, msb_first, stop_first, since_tx=None))]
    fn cs_grid<'py>(
        &self,
        py: Python<'py>,
        positions: Option<Vec<f64>>,
        duration: f64,
        baud: usize,
        frequencies: [(i64, u64); 2],
        threshold: f64,
        msb_first: bool,
        stop_first: bool,
        since_tx: Option<i64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.start != 0 || positions.is_some() == since_tx.is_some() {
            return Err(invalid(
                "CS grid needs relative audio and positions or since_tx",
            ));
        }
        if since_tx.is_some() && (baud != 100 || duration != 0.12) {
            return Err(invalid("anchored grid requires 100 Bd and 0.12 s"));
        }
        let frequencies = frequencies.map(|(n, d)| Frequency::new(n, d));
        let [a, b] = frequencies;
        let config = Config {
            baud,
            duration,
            frequencies: [a.map_err(invalid)?, b.map_err(invalid)?],
            threshold,
            msb_first,
            stop_first,
        };
        let arithmetic = Arithmetic::from_id(&self.arithmetic_id).map_err(invalid)?;
        let begin = std::time::Instant::now();
        let positions = positions.unwrap_or_else(|| {
            p1_grid::anchored_positions(self.samples.len(), since_tx.unwrap()).to_vec()
        });
        let grid = py
            .detach(|| p1_grid::read(&self.samples, &positions, &config, arithmetic))
            .map_err(invalid)?;
        let native_ns = begin.elapsed().as_nanos() as u64;
        let record = PyDict::new(py);
        record.set_item("stages", p1_grid::STAGES)?;
        record.set_item("backend", "native-p1-v1")?;
        record.set_item("arithmetic_id", &self.arithmetic_id)?;
        record.set_item("support", (0, self.samples.len()))?;
        record.set_item("baud", baud)?;
        record.set_item("scorer", (12, 2, "sum-abs-difference-minus-tail-envelope"))?;
        record.set_item("positions", positions)?;
        record.set_item("selected", grid.selected)?;
        record.set_item("native_ns", native_ns)?;
        let counts = PyDict::new(py);
        let c = grid.counts;
        counts.set_item("series_requests", c.series_requests)?;
        counts.set_item("series_evaluations", c.series_evaluations)?;
        counts.set_item("unique_series_keys", c.unique_series_keys)?;
        let full = usize::from(c.series_evaluations != 0);
        counts.set_item("full_series_evaluations", full)?;
        counts.set_item("boundary_series_evaluations", c.series_evaluations - full)?;
        counts.set_item("tone_requests", c.tone_requests)?;
        counts.set_item("tone_evaluations", c.tone_evaluations)?;
        counts.set_item("unique_tone_keys", c.unique_tone_keys)?;
        counts.set_item("eye_requests", c.eye_requests)?;
        counts.set_item("eye_evaluations", c.eye_evaluations)?;
        counts.set_item("unique_eye_keys", c.unique_eye_keys)?;
        counts.set_item("profile_evaluations", c.profile_evaluations)?;
        record.set_item("counts", counts)?;
        let trials = PyList::empty(py);
        for (order, t) in grid.trials.into_iter().enumerate() {
            let row = PyDict::new(py);
            row.set_item("order", order)?;
            row.set_item("position", t.position)?;
            row.set_item("bounds", t.bounds)?;
            row.set_item(
                "padding",
                (
                    0,
                    if t.winner.is_some() {
                        2 * 48000 / baud
                    } else {
                        0
                    },
                ),
            )?;
            row.set_item("eye_winner", t.winner)?;
            row.set_item("eye_margin", t.margin)?;
            row.set_item("scores", f64_bytes(py, &t.scores))?;
            row.set_item("bits", t.bits)?;
            row.set_item("bit_margins", t.bit_margins)?;
            row.set_item("cs", t.cs)?;
            row.set_item("excess", t.excess)?;
            row.set_item("excess_margin", t.excess.map(|v| v - threshold))?;
            row.set_item("reason", t.reason)?;
            trials.append(row)?;
        }
        record.set_item("trials", trials)?;
        Ok(record)
    }
}

#[pyclass(module = "hfmodem.core._dsp")]
struct RxP1Tones {
    bank: ToneBank,
}

#[pymethods]
impl RxP1Tones {
    #[new]
    #[pyo3(signature = (start, capacity, frequencies, arithmetic_id = "p1-f32-scalar-h64-v1"))]
    fn new(
        start: i64,
        capacity: usize,
        frequencies: [(i64, u64); 2],
        arithmetic_id: &str,
    ) -> PyResult<Self> {
        let [a, b] = frequencies;
        let frequencies = [Frequency::new(a.0, a.1), Frequency::new(b.0, b.1)];
        let [a, b] = frequencies;
        Ok(Self {
            bank: ToneBank::with_arithmetic(
                start,
                capacity,
                [a.map_err(invalid)?, b.map_err(invalid)?],
                Arithmetic::from_id(arithmetic_id).map_err(invalid)?,
            )
            .map_err(invalid)?,
        })
    }

    fn push(&mut self, py: Python<'_>, owned: &RxOwnedBuffer) -> PyResult<u64> {
        if owned.arithmetic_id != self.bank.arithmetic().id() {
            return Err(invalid("tone kernel arithmetic identity mismatch"));
        }
        let begin = std::time::Instant::now();
        py.detach(|| self.bank.push(owned.start, &owned.samples))
            .map_err(invalid)?;
        Ok(begin.elapsed().as_nanos() as u64)
    }

    #[getter]
    fn start(&self) -> i64 {
        self.bank.support().start
    }

    #[getter]
    fn end(&self) -> i64 {
        self.bank.support().end
    }

    #[getter]
    fn allocated_bytes(&self) -> usize {
        self.bank.allocated_bytes()
    }

    fn series<'py>(
        &self,
        py: Python<'py>,
        start: i64,
        length: usize,
        sps: usize,
        pad: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let begin = std::time::Instant::now();
        let series = py
            .detach(|| self.bank.read(start, length, sps, pad))
            .map_err(invalid)?;
        let native_ns = begin.elapsed().as_nanos() as u64;
        let record = PyDict::new(py);
        record.set_item("stage", p1_tones::STAGE)?;
        record.set_item("support", (series.support.start, series.support.end))?;
        record.set_item("padding", series.padding)?;
        record.set_item(
            "available",
            (self.bank.support().start, self.bank.support().end),
        )?;
        record.set_item("arithmetic_id", self.bank.arithmetic().id())?;
        record.set_item("backend", "native-p1-v1")?;
        record.set_item("native_ns", native_ns)?;
        let allocation_peak = self.bank.allocated_bytes()
            + series.sums.capacity() * size_of::<[[f32; 2]; 2]>()
            + (series.magnitudes.capacity() + series.powers.capacity()) * size_of::<[f32; 2]>()
            + series.sums.len() * size_of::<[[f32; 2]; 2]>();
        record.set_item("allocation_peak_bytes", allocation_peak)?;
        record.set_item("sums", complex_bytes(py, &series.sums))?;
        drop(series.sums);
        record.set_item("magnitudes", array_bytes(py, &series.magnitudes))?;
        drop(series.magnitudes);
        record.set_item("powers", array_bytes(py, &series.powers))?;
        Ok(record)
    }
}

fn array_bytes<'py, const N: usize>(py: Python<'py>, values: &[[f32; N]]) -> Bound<'py, PyBytes> {
    let bytes = values
        .iter()
        .flatten()
        .flat_map(|x| x.to_ne_bytes())
        .collect::<Vec<_>>();
    PyBytes::new(py, &bytes)
}

fn complex_bytes<'py>(py: Python<'py>, values: &[[[f32; 2]; 2]]) -> Bound<'py, PyBytes> {
    let bytes = values
        .iter()
        .flatten()
        .flatten()
        .flat_map(|x| x.to_ne_bytes())
        .collect::<Vec<_>>();
    PyBytes::new(py, &bytes)
}

#[pyclass(module = "hfmodem.core._dsp")]
struct RxP1Hann {
    bank: HannBank,
    arithmetic_id: String,
}

#[pymethods]
impl RxP1Hann {
    #[new]
    fn new(start: i64, capacity: usize, generation: u64, arithmetic_id: &str) -> PyResult<Self> {
        identity::validate(arithmetic_id).map_err(invalid)?;
        Ok(Self {
            bank: HannBank::new(start, capacity, generation).map_err(invalid)?,
            arithmetic_id: arithmetic_id.to_owned(),
        })
    }

    #[getter]
    fn start(&self) -> i64 {
        self.bank.support().start
    }

    #[getter]
    fn end(&self) -> i64 {
        self.bank.support().end
    }

    #[getter]
    fn allocated_bytes(&self) -> usize {
        self.bank.allocated_bytes()
    }

    fn reset(&mut self, start: i64, generation: u64) -> PyResult<()> {
        self.bank.reset(start, generation).map_err(invalid)
    }

    fn push(&mut self, py: Python<'_>, owned: &RxOwnedBuffer) -> PyResult<u64> {
        if owned.arithmetic_id != self.arithmetic_id {
            return Err(invalid("Hann kernel arithmetic identity mismatch"));
        }
        let begin = std::time::Instant::now();
        py.detach(|| self.bank.push(owned.start, &owned.samples))
            .map_err(invalid)?;
        Ok(begin.elapsed().as_nanos() as u64)
    }

    fn profile<'py>(
        &mut self,
        py: Python<'py>,
        start: i64,
        length: usize,
        pad: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let begin = std::time::Instant::now();
        let profile = py
            .detach(|| self.bank.profile(start, length, pad))
            .map_err(invalid)?;
        let native_ns = begin.elapsed().as_nanos() as u64;
        let record = PyDict::new(py);
        record.set_item("stage", p1_hann::STAGE)?;
        record.set_item("subtype", "profile")?;
        record.set_item("backend", "native-p1-v1")?;
        record.set_item("arithmetic_id", &self.arithmetic_id)?;
        record.set_item("generation_id", self.bank.generation())?;
        record.set_item("support", (profile.support.start, profile.support.end))?;
        record.set_item(
            "available",
            (self.bank.support().start, self.bank.support().end),
        )?;
        record.set_item("padding", profile.padding)?;
        record.set_item("computed_blocks", profile.computed_blocks)?;
        record.set_item("shared_blocks", profile.shared_blocks)?;
        record.set_item("native_ns", native_ns)?;
        record.set_item(
            "allocation_peak_bytes",
            self.bank.allocated_bytes() + 2 * profile.allocated_bytes(),
        )?;
        record.set_item("p1", f64_bytes(py, &profile.p1))?;
        record.set_item("wide", f64_bytes(py, &profile.wide))?;
        record.set_item("centres", f64_bytes(py, &profile.centres))?;
        record.set_item(
            "magnitudes",
            f64_bytes(py, profile.magnitudes.as_flattened()),
        )?;
        Ok(record)
    }
}

fn f64_bytes<'py>(py: Python<'py>, values: &[f64]) -> Bound<'py, PyBytes> {
    let bytes = values
        .iter()
        .flat_map(|x| x.to_ne_bytes())
        .collect::<Vec<_>>();
    PyBytes::new(py, &bytes)
}

#[pyfunction]
pub fn rx_arithmetic_identity<'py>(py: Python<'py>, id: &str) -> PyResult<Bound<'py, PyDict>> {
    identity::validate(id).map_err(invalid)?;
    let record = PyDict::new(py);
    for (key, value) in [
        ("arithmetic_id", id),
        ("sample_type", "f32"),
        ("hann_type", "f64"),
        ("statistics_type", "f64"),
        ("fma_policy", "separate multiply/add; no contraction"),
        (
            "reduction_order",
            "sequential f32 TwoSum within absolute blocks of 8 and block prefixes; corrected block difference then left/right endpoints; read compares f64 re*re + im*im of f32 sums; Hann sequential f64 48-sample rectangular sums, 20 fixed rotations per frame, three-term factorisation, magnitude median",
        ),
        (
            "oscillator",
            "tones: reduced rational absolute phase; f64 sin_cos rounded to f32; Hann: exact rational block-local f64 sin_cos tables",
        ),
        (
            "rebase",
            "tones: absolute sample multiples of 4096; independent of input blocks; Hann: fresh local phase per 48-sample block, fixed frame-relative rotations",
        ),
        ("sqrt", "Rust f32::sqrt / f64::sqrt; no reciprocal estimate"),
        (
            "live_fft",
            if id == identity::LIVE {
                "scalar RustFFT f64 sub-plans <=2048; four-step Cooley-Tukey, Bluestein power-of-two convolution; forward per-length sin_cos tables; fixed traversal; no replay"
            } else if id == identity::PLAIN {
                "pinned scalar RustFFT f64; checkpoints between complete transforms; no replay"
            } else {
                "f64 mixed-radix, prime Bluestein convolution, scalar RustFFT leaves <=256 points; fixed enumeration, no replay"
            },
        ),
        (
            "denormal_mode",
            if id != identity::NEON {
                "IEEE gradual underflow; FTZ/DAZ disabled; AArch64 FPCR.FZ=0 / ARMv7 FPSCR.FZ=0 required; round-to-nearest ties-even"
            } else {
                "AArch64: IEEE gradual underflow, FPCR.FZ=0, FTZ/DAZ disabled; ARMv7: Advanced SIMD flushes subnormal operands and nonzero results tiny before rounding to signed zero, scalar VFP sqrt remains gradual; FPSCR.FZ=0 required; round-to-nearest ties-even"
            },
        ),
        (
            "parity",
            if id != identity::NEON {
                "diagnostic reference; signed zero follows sequential IEEE operations"
            } else {
                "AArch64: bit-identical to scalar for all accepted finite inputs; ARMv7: bit-identical unless a SIMD operand is subnormal or a nonzero result is tiny before rounding; flushing differences may propagate to normal values and decisions; signed zero follows the same operation order"
            },
        ),
        (
            "implementation",
            if id != identity::NEON {
                "scalar f32 P1 tones and original-grid reads (ARMv7 uses scalar VFP); frame-local f64 symmetric Hann profile; receiver not implemented"
            } else {
                "NEON f32 P1 tones (mark.re, mark.im, space.re, space.im); frame-local f64 symmetric Hann profile; receiver not implemented"
            },
        ),
    ] {
        record.set_item(key, value)?;
    }
    record.set_item("admitted", false)?;
    Ok(record)
}

use hfmodem_engine::receive::{
    crc::Variant,
    p1_packet,
    p1_packet::{CRC, DECISION, DEMOD, Key, SYNC, head},
};
fn bytes<'py>(py: Python<'py>, values: &[u8]) -> Bound<'py, PyBytes> {
    PyBytes::new(py, values)
}

fn key_record<'py>(py: Python<'py>, key: &Key) -> (usize, u8, Bound<'py, PyBytes>) {
    (key.0, key.1, bytes(py, &key.2))
}

#[pyfunction]
fn rx_p1_crc_rows<'py>(
    py: Python<'py>,
    data: &[u8],
    rows: usize,
    cols: usize,
    variant: &str,
) -> PyResult<Vec<u16>> {
    if rows.checked_mul(cols) != Some(data.len()) {
        return Err(invalid("inconsistent CRC shape"));
    }
    if data.len() > 64 * 1024 * 1024 || rows > 32 * 1024 * 1024 {
        return Err(invalid("CRC input or output exceeds 64 MiB limit"));
    }
    let variant = Variant::from_name(variant).map_err(invalid)?;
    Ok(py.detach(|| variant.rows(data, rows, cols)))
}

#[pyfunction]
#[pyo3(signature = (owned, observation_limit=1024))]
fn rx_p1_packet_read<'py>(
    py: Python<'py>,
    owned: &RxOwnedBuffer,
    observation_limit: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (samples, start, arithmetic_id) = owned.packet_input();
    let begin = std::time::Instant::now();
    let (reads, passes) = py
        .detach(|| p1_packet::read(samples, start, arithmetic_id, observation_limit))
        .map_err(invalid)?;
    let native_ns = begin.elapsed().as_nanos() as u64;
    let result = PyDict::new(py);
    result.set_item("backend", "native-p1-v1")?;
    result.set_item("arithmetic_id", arithmetic_id)?;
    result.set_item("support", (start, start + samples.len() as i64))?;
    result.set_item("native_ns", native_ns)?;
    let prepared = PyList::empty(py);
    for read in &reads {
        let record = PyDict::new(py);
        record.set_item("stage", SYNC)?;
        record.set_item("baud", read.baud)?;
        record.set_item("nbytes", read.nbytes)?;
        record.set_item("onsets", read.onsets.as_slice())?;
        record.set_item("onset_margins", read.onset_margins.as_slice())?;
        record.set_item("starts", read.starts.as_slice())?;
        record.set_item("edge", read.edge.as_slice())?;
        record.set_item("candidate_count", read.starts.len())?;
        let demod = PyDict::new(py);
        demod.set_item("stage", DEMOD)?;
        demod.set_item("frames", bytes(py, &read.frames))?;
        demod.set_item("hard_power_margins", read.hard_margins.as_slice())?;
        record.set_item("demod", demod)?;
        let crc = PyDict::new(py);
        crc.set_item("stage", CRC)?;
        crc.set_item("skips", [1, head(read.baud).len()])?;
        crc.set_item(
            "masks",
            read.masks.iter().map(|m| bytes(py, m)).collect::<Vec<_>>(),
        )?;
        crc.set_item(
            "survivor_counts",
            read.masks
                .each_ref()
                .map(|m| m.iter().map(|&b| b as usize).sum::<usize>()),
        )?;
        record.set_item("crc", crc)?;
        prepared.append(record)?;
    }
    result.set_item("prepared", prepared)?;
    let output = PyList::empty(py);
    for (pass_id, pass) in passes.iter().enumerate() {
        let record = PyDict::new(py);
        record.set_item("stage", DECISION)?;
        record.set_item("breakin", pass_id != 0)?;
        let evidence = PyList::empty(py);
        let masks = PyList::empty(py);
        for (read_id, entries) in pass.evidence.iter().enumerate() {
            let read = &reads[read_id];
            let candidates = PyList::empty(py);
            for e in entries {
                let entry = PyDict::new(py);
                entry.set_item("stage", DEMOD)?;
                entry.set_item("index", e.index)?;
                entry.set_item("invert", e.invert)?;
                entry.set_item("eye", e.eye)?;
                entry.set_item("eye_margin", e.eye - 0.50)?;
                entry.set_item("floor", e.floor)?;
                entry.set_item("prefix_margins", e.prefix_margins.as_slice())?;
                entry.set_item("bits", e.bits.as_slice())?;
                entry.set_item("up", e.up.as_slice())?;
                entry.set_item("eaten", e.eaten.as_slice())?;
                entry.set_item("prefix_ok", e.prefix_ok)?;
                let mask = if e.invert { 0xff } else { 0 };
                let frame: Vec<_> = read.frames[e.index * read.nbytes..(e.index + 1) * read.nbytes]
                    .iter()
                    .map(|b| b ^ mask)
                    .collect();
                let skip = if pass_id == 0 {
                    1
                } else {
                    head(read.baud).len()
                };
                entry.set_item("frame", bytes(py, &frame))?;
                entry.set_item("crc_input", bytes(py, &frame[skip..read.nbytes - 2]))?;
                entry.set_item(
                    "computed_crc",
                    Variant::X25.checksum(&frame[skip..read.nbytes - 2], false),
                )?;
                entry.set_item(
                    "expected_crc",
                    u16::from_le_bytes([frame[read.nbytes - 2], frame[read.nbytes - 1]]),
                )?;
                entry.set_item(
                    "dedup_key",
                    key_record(
                        py,
                        &(
                            read.baud,
                            frame[read.nbytes - 3],
                            frame[skip..read.nbytes - 3].try_into().unwrap(),
                        ),
                    ),
                )?;
                candidates.append(entry)?;
            }
            evidence.append(candidates)?;
            masks.append(
                pass.masks[read_id]
                    .iter()
                    .map(|m| bytes(py, m))
                    .collect::<Vec<_>>(),
            )?;
        }
        record.set_item("evidence", evidence)?;
        record.set_item("masks", masks)?;
        let packets = PyList::empty(py);
        for packet in &pass.packets {
            let item = PyDict::new(py);
            item.set_item("payload", bytes(py, &packet.payload))?;
            item.set_item("field", bytes(py, &packet.key.2))?;
            item.set_item("status", packet.status)?;
            item.set_item("header", packet.header)?;
            item.set_item("baud", packet.baud)?;
            item.set_item("inverted", packet.invert)?;
            item.set_item("breakin", packet.breakin)?;
            item.set_item("start", packet.start)?;
            item.set_item("read_index", packet.read)?;
            item.set_item("evidence_index", packet.evidence)?;
            item.set_item("dedup_key", key_record(py, &packet.key))?;
            packets.append(item)?;
        }
        record.set_item("packets", packets)?;
        output.append(record)?;
    }
    result.set_item("passes", output)?;
    Ok(result)
}

use hfmodem_engine::receive::{
    p1_profile as profile, p1_rolling as rolling,
    p1_rolling::{CS, Frames, Observation, Request},
};
fn request_record<'py>(py: Python<'py>, req: &Request) -> PyResult<Bound<'py, PyDict>> {
    let r = PyDict::new(py);
    r.set_item("kind", req.kind)?;
    r.set_item("segment", (req.start, req.end))?;
    r.set_item("t0", req.t0)?;
    r.set_item("dur", req.dur)?;
    r.set_item("centre", req.centre)?;
    Ok(r)
}

#[pyclass(module = "hfmodem.core._dsp")]
struct RxP1Rolling {
    inner: rolling::RxP1Rolling,
}
#[pymethods]
impl RxP1Rolling {
    #[new]
    #[pyo3(signature=(owned, hop_s=0.5, acquiring=false, p1_controls=true, linked=false, mycall=None, strict=false, observation_limit=1024))]
    fn new(
        owned: &RxOwnedBuffer,
        hop_s: f64,
        acquiring: bool,
        p1_controls: bool,
        linked: bool,
        mycall: Option<String>,
        strict: bool,
        observation_limit: usize,
    ) -> PyResult<Self> {
        let (audio, _, arithmetic) = owned.packet_input();
        let inner = rolling::RxP1Rolling::new(
            audio,
            arithmetic,
            hop_s,
            acquiring,
            p1_controls,
            linked,
            mycall,
            strict,
            observation_limit,
        )
        .map_err(invalid)?;
        Ok(Self { inner })
    }
    #[pyo3(signature=(cs=None, frames=None))]
    fn advance<'py>(
        &mut self,
        py: Python<'py>,
        cs: Option<CS>,
        frames: Option<Frames>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let request = py
            .detach(|| self.inner.advance(cs, frames))
            .map_err(invalid)?;
        if let Some(req) = request {
            let r = request_record(py, &req)?;
            r.set_item("mycall", self.inner.mycall())?;
            r.set_item("strict", self.inner.strict())?;
            r.set_item("done", false)?;
            Ok(r)
        } else {
            self.record(py)
        }
    }
}
impl RxP1Rolling {
    fn record<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let record = self.inner.record();
        let r = PyDict::new(py);
        r.set_item("done", true)?;
        r.set_item("complete", false)?;
        r.set_item("backend", "native-p1-v1")?;
        r.set_item("arithmetic_id", record.arithmetic_id)?;
        r.set_item(
            "stages",
            [
                "RX_STAGE:p1.front_end:v1",
                "RX_STAGE:p1.sync_timing:v1",
                "RX_STAGE:p1.decision:v1",
            ],
        )?;
        r.set_item(
            "native",
            ["profile/runs", "spectrum/fsk", "p2_marker_veto", "packets"],
        )?;
        r.set_item(
            "supplied",
            [
                "decode_control_signal",
                "acquire_control_signal",
                "decode_connect",
                "decode_call_b_all",
                "search_calls",
            ],
        )?;
        r.set_item("timing_ns", record.times)?;
        r.set_item("markers", record.markers)?;
        let requests = PyList::empty(py);
        for req in record.requests {
            requests.append(request_record(py, req)?)?;
        }
        r.set_item("requests", requests)?;
        let events = PyList::empty(py);
        for o in record.observations {
            let e = PyDict::new(py);
            match o {
                Observation::Control(t, c, acquired) => {
                    e.set_item("t", t)?;
                    e.set_item(
                        "kind",
                        if c.0 >= 4 && !acquired {
                            "unassigned"
                        } else {
                            "cs"
                        },
                    )?;
                    e.set_item("control", c)?;
                    e.set_item("acquired", acquired)?;
                }
                Observation::Connect(t, c, kind) => {
                    e.set_item("t", t)?;
                    e.set_item("kind", kind)?;
                    e.set_item("connect", c)?;
                }
                Observation::Packet(start, p) => {
                    e.set_item("t", *start as f64 / 48000.0)?;
                    e.set_item("kind", "packet")?;
                    e.set_item("start", start)?;
                    e.set_item("payload", PyBytes::new(py, &p.payload))?;
                    e.set_item("field", PyBytes::new(py, &p.key.2))?;
                    e.set_item("status", p.status)?;
                    e.set_item("baud", p.baud)?;
                    e.set_item("breakin", p.breakin)?;
                }
                Observation::Presence(t, p) => {
                    e.set_item("t", t)?;
                    e.set_item("kind", if p.is_some() { "p1reply" } else { "fsk" })?;
                    e.set_item("reply", p)?;
                }
            }
            events.append(e)?;
        }
        r.set_item("observations", events)?;
        Ok(r)
    }
}

#[pyfunction]
fn rx_p1_profile<'py>(py: Python<'py>, owned: &RxOwnedBuffer) -> PyResult<Bound<'py, PyDict>> {
    let (audio, _, arithmetic) = owned.packet_input();
    let (p, runs, fsk, centres, reply, tones) = py
        .detach(|| -> Result<_, &'static str> { rolling::profile(audio, arithmetic) })
        .map_err(invalid)?;
    let r = PyDict::new(py);
    r.set_item(
        "profile",
        (p.p1.into_vec(), p.wide.into_vec(), p.centres.into_vec()),
    )?;
    r.set_item("bursts", profile::cs_length(&runs).into_vec())?;
    r.set_item("runs", runs)?;
    r.set_item("fsk", fsk.0)?;
    r.set_item("fsk_margins", fsk.1)?;
    r.set_item("centres", centres.0)?;
    r.set_item("centre_margins", centres.1)?;
    r.set_item("reply", reply)?;
    r.set_item("reply_tones", tones)?;
    Ok(r)
}
#[pyfunction]
fn rx_p1_runs(p1: Vec<f64>, wide: Vec<f64>, ts: Vec<f64>) -> PyResult<Vec<(f64, f64)>> {
    if p1.len() != wide.len()
        || p1.len() != ts.len()
        || p1.len() > 16000
        || p1.iter().chain(&wide).chain(&ts).any(|x| !x.is_finite())
    {
        return Err(invalid("invalid profile"));
    }
    Ok(profile::runs(&p1, &wide, &ts))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RxOwnedBuffer>()?;
    m.add_class::<RxP1Tones>()?;
    m.add_class::<RxP1Hann>()?;
    m.add_class::<RxP1Rolling>()?;
    m.add_function(wrap_pyfunction!(rx_arithmetic_identity, m)?)?;
    m.add_function(wrap_pyfunction!(rx_p1_crc_rows, m)?)?;
    m.add_function(wrap_pyfunction!(rx_p1_packet_read, m)?)?;
    m.add_function(wrap_pyfunction!(rx_p1_profile, m)?)?;
    m.add_function(wrap_pyfunction!(rx_p1_runs, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_sizes_and_ranges() {
        assert!(byte_length(usize::MAX).is_err());
        assert!(byte_length(MAX_BYTES / 4 + 1).is_err());
        assert!(read_range(usize::MAX, 1, 10).is_err());
        assert!(read_range(11, 0, 10).is_err());
        assert_eq!(read_range(10, 0, 10).unwrap(), 10..10);
    }
}
