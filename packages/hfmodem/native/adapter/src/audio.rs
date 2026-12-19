// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The audio IO callback, with no interpreter on its thread.
//!
//! PortAudio calls `stream_callback` directly. It copies capture into rings,
//! plays an armed burst on the stream's own frame counter and wakes one waiting
//! thread. It takes no lock, allocates and frees nothing and never enters the
//! interpreter; the wake is its one call into the OS. A host that finds its IO
//! cycle over budget skips the cycle, and a skipped cycle moves the session's
//! grid in both directions.
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyByteArray;
use std::cell::UnsafeCell;
use std::ffi::{c_int, c_ulong, c_void};
use std::ptr::null_mut;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

const INPUT_OVERFLOW: u32 = 2;

#[pyfunction]
fn adc_residual_spread(py: Python<'_>, mut residuals: Vec<f64>) -> f64 {
    py.detach(move || {
        let n = residuals.len();
        if n < 8 {
            return 0.0;
        }
        if residuals.iter().any(|x| x.is_nan()) {
            return f64::NAN;
        }
        residuals.sort_unstable_by(f64::total_cmp);
        let median = if n % 2 == 0 {
            (residuals[n / 2 - 1] + residuals[n / 2]) / 2.0
        } else {
            residuals[n / 2]
        };
        for x in &mut residuals {
            *x = (*x - median).abs();
        }
        if residuals.iter().any(|x| x.is_nan()) {
            return f64::NAN;
        }
        residuals.sort_unstable_by(f64::total_cmp);
        let index = (n - 1) as f64 * 0.9;
        let lo = index.floor() as usize;
        let hi = (lo + 1).min(n - 1);
        let fraction = index - lo as f64;
        let (a, b) = (residuals[lo], residuals[hi]);
        // Match NumPy's linear quantile interpolation from its nearer endpoint.
        if fraction >= 0.5 {
            b - (b - a) * (1.0 - fraction)
        } else {
            a + (b - a) * fraction
        }
    })
}

/// One producer, one consumer, a power-of-two capacity.
struct Ring<T> {
    slots: Box<[UnsafeCell<T>]>,
    head: AtomicUsize,
    tail: AtomicUsize,
}

// SAFETY: the producer alone writes slots in [tail, head + capacity) and the
// consumer alone reads [head, tail); the atomics publish each side's progress.
unsafe impl<T: Send> Sync for Ring<T> {}

impl<T: Copy + Default> Ring<T> {
    fn new(capacity: usize) -> Self {
        let slots = (0..capacity.next_power_of_two())
            .map(|_| UnsafeCell::new(T::default()))
            .collect();
        Self {
            slots,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    fn len(&self) -> usize {
        self.tail
            .load(Acquire)
            .wrapping_sub(self.head.load(Acquire))
    }

    fn room(&self) -> usize {
        self.slots.len() - self.len()
    }

    /// Producer. The caller has checked `room`.
    fn push(&self, count: usize, mut item: impl FnMut(usize) -> T) {
        let tail = self.tail.load(Relaxed);
        let mask = self.slots.len() - 1;
        for i in 0..count {
            // SAFETY: producer-owned slot, see the Sync impl.
            unsafe { *self.slots[tail.wrapping_add(i) & mask].get() = item(i) };
        }
        self.tail.store(tail.wrapping_add(count), Release);
    }

    /// Consumer. The caller has checked `len`.
    fn pop(&self, count: usize, mut take: impl FnMut(usize, T)) {
        let head = self.head.load(Relaxed);
        let mask = self.slots.len() - 1;
        for i in 0..count {
            // SAFETY: consumer-owned slot, see the Sync impl.
            take(i, unsafe { *self.slots[head.wrapping_add(i) & mask].get() });
        }
        self.head.store(head.wrapping_add(count), Release);
    }
}

#[derive(Clone, Copy, Default)]
struct Block {
    n0: i64,
    frames: u32,
    flags: u32,
    adc: f64,
    current: f64,
    dac: f64,
    now: f64,
    generation: u64,
    source: u32,
    offset: u32,
    count: u32,
    done: bool,
}

/// Whether a burst plays is settled once, by whichever side gets there first:
/// the callback takes one whose first frame is still ahead, and `arm` calls one
/// late that the frame counter has passed.
const PENDING: u8 = 0;
const TAKEN: u8 = 1;
const LATE: u8 = 2;

struct Burst {
    at: i64,
    generation: u64,
    samples: Box<[f32]>,
    fate: AtomicU8,
    /// The callback's, once it holds the burst: the next one waiting to retire.
    next: *mut Burst,
}

struct Io {
    channels: (usize, usize),
    frames: AtomicI64,
    /// The end of the block the callback last entered, published before that
    /// callback looks for an armed burst.
    horizon: AtomicI64,
    dropped: AtomicU64,
    blocks: Ring<Block>,
    capture: Ring<f32>,
    sent: Ring<f32>,
    armed: AtomicPtr<Burst>,
    cancelled: AtomicU64,
    spent: Ring<usize>,
    playing: UnsafeCell<*mut Burst>,
    retiring: UnsafeCell<*mut Burst>,
    /// The generation of a burst that finished in a block the rings had no
    /// room for, until a block that reaches Python can say so.
    unsaid: UnsafeCell<u64>,
    epoch: (Instant, f64),
    waiter: OnceLock<Thread>,
}

// SAFETY: `playing`, `retiring` and `unsaid` belong to whichever single thread
// runs `process`; all other shared state is atomic or a `Ring`.
unsafe impl Sync for Io {}
unsafe impl Send for Io {}

impl Io {
    fn now(&self) -> f64 {
        self.epoch.1 + self.epoch.0.elapsed().as_secs_f64()
    }

    /// Queue a burst this thread is done with. `release` hands it on.
    ///
    /// # Safety
    /// Only the thread in `process`, with a burst it took from `armed`.
    unsafe fn retire(&self, burst: *mut Burst) {
        if !burst.is_null() {
            // SAFETY: the caller's contract; nothing else reads `next` or `retiring`.
            unsafe {
                let retiring = &mut *self.retiring.get();
                (*burst).next = *retiring;
                *retiring = burst;
            }
        }
    }

    /// Hand retired bursts to Python, which frees them off this thread. One
    /// `spent` has no room for waits here for the next block.
    ///
    /// # Safety
    /// Only the thread in `process`.
    unsafe fn release(&self) {
        // SAFETY: the caller's contract, and a retired burst lives until reaped.
        unsafe {
            let retiring = &mut *self.retiring.get();
            while !retiring.is_null() && self.spent.room() > 0 {
                let burst = *retiring;
                *retiring = (*burst).next;
                self.spent.push(1, |_| burst as usize);
            }
        }
    }

    fn reap(&self) {
        let count = self.spent.len();
        // SAFETY: each pointer came from Box::into_raw in `arm` and was retired once.
        self.spent.pop(count, |_, burst| {
            drop(unsafe { Box::from_raw(burst as *mut Burst) })
        });
    }

    /// # Safety
    /// `input` holds `frames * channels.0` samples or is null, `output` holds
    /// `frames * channels.1` or is null, and no other thread is in `process`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn process(
        &self,
        input: *const f32,
        output: *mut f32,
        frames: usize,
        (adc, current, dac): (f64, f64, f64),
        flags: u32,
        now: f64,
    ) {
        let n0 = self.frames.load(Relaxed);
        self.horizon.store(n0 + frames as i64, Release);
        let mut block = Block {
            n0,
            frames: frames as u32,
            flags,
            adc,
            current,
            dac,
            now,
            ..Block::default()
        };
        let mut played: &[f32] = &[];
        if !output.is_null() {
            // SAFETY: the caller's contract on `output`.
            let out = unsafe { std::slice::from_raw_parts_mut(output, frames * self.channels.1) };
            out.fill(0.0);
            played = unsafe { self.fill(out, n0, &mut block) };
        }
        // SAFETY: only this thread touches `unsaid`.
        let unsaid = unsafe { &mut *self.unsaid.get() };
        if self.blocks.room() > 0
            && self.capture.room() >= frames
            && self.sent.room() >= played.len()
        {
            let step = self.channels.0;
            // SAFETY: the caller's contract on `input`.
            self.capture.push(frames, |i| {
                if input.is_null() {
                    0.0
                } else {
                    unsafe { *input.add(i * step) }
                }
            });
            self.sent.push(played.len(), |i| played[i]);
            if *unsaid != 0 && block.count == 0 && !block.done {
                (block.generation, block.done) = (std::mem::take(unsaid), true);
            }
            self.blocks.push(1, |_| block);
        } else {
            self.dropped.fetch_add(frames as u64, Relaxed);
            // The burst played whether or not its last block is kept, and
            // Python waits on being told.
            if block.done {
                *unsaid = block.generation;
            }
        }
        // Only now: Python frees a released burst, and `played` borrows one.
        unsafe { self.release() };
        self.frames.store(n0 + frames as i64, Release);
        if let Some(waiter) = self.waiter.get() {
            waiter.unpark();
        }
    }

    /// The exact intersection of the burst with this block, so a burst that
    /// begins mid-block begins mid-block. Returns what it wrote.
    ///
    /// A burst arrives whole or not at all: one whose first frame has passed
    /// by the time it is taken is retired unplayed, and what was playing goes on.
    unsafe fn fill<'a>(&'a self, out: &mut [f32], n0: i64, block: &mut Block) -> &'a [f32] {
        // SAFETY: only this thread touches `playing`, and a taken burst lives
        // until Python reaps it, after `release`.
        let playing = unsafe { &mut *self.playing.get() };
        let fresh = self.armed.swap(null_mut(), AcqRel);
        if !fresh.is_null() {
            let fate = unsafe { &(*fresh).fate };
            let late = n0 > unsafe { (*fresh).at }
                || fate
                    .compare_exchange(PENDING, TAKEN, AcqRel, Acquire)
                    .is_err();
            if late {
                fate.store(LATE, Release);
            }
            unsafe {
                self.retire(if late {
                    fresh
                } else {
                    std::mem::replace(playing, fresh)
                })
            };
        }
        if playing.is_null() {
            return &[];
        }
        let burst = unsafe { &**playing };
        if burst.generation <= self.cancelled.load(Acquire) {
            unsafe { self.retire(std::mem::replace(playing, null_mut())) };
            return &[];
        }
        let end = burst.at + burst.samples.len() as i64;
        let (lo, hi) = (n0.max(burst.at), (n0 + block.frames as i64).min(end));
        block.generation = burst.generation;
        let mut played: &[f32] = &[];
        if hi > lo {
            played = &burst.samples[(lo - burst.at) as usize..(hi - burst.at) as usize];
            let width = self.channels.1;
            let first = (lo - n0) as usize;
            for (frame, sample) in out[first * width..].chunks_exact_mut(width).zip(played) {
                frame.fill(*sample);
            }
            block.source = (lo - burst.at) as u32;
            block.offset = first as u32;
            block.count = played.len() as u32;
        }
        if n0 + block.frames as i64 >= end {
            block.done = true;
            unsafe { self.retire(std::mem::replace(playing, null_mut())) };
        }
        played
    }
}

impl Drop for Io {
    fn drop(&mut self) {
        self.reap();
        let mut retiring = *self.retiring.get_mut();
        for burst in [self.armed.swap(null_mut(), AcqRel), *self.playing.get_mut()] {
            if !burst.is_null() {
                // SAFETY: an unretired burst from Box::into_raw, owned here at the end.
                drop(unsafe { Box::from_raw(burst) });
            }
        }
        while !retiring.is_null() {
            // SAFETY: as above, for the ones `spent` had no room for.
            let burst = unsafe { Box::from_raw(retiring) };
            retiring = burst.next;
        }
    }
}

#[repr(C)]
struct TimeInfo {
    adc: f64,
    current: f64,
    dac: f64,
}

/// A `PaStreamCallback`. `user` is the `Io` behind an `AudioIo`.
unsafe extern "C" fn stream_callback(
    input: *const c_void,
    output: *mut c_void,
    frames: c_ulong,
    time: *const TimeInfo,
    status: c_ulong,
    user: *mut c_void,
) -> c_int {
    // SAFETY: PortAudio passes the userdata and buffers the stream was opened with.
    unsafe {
        let io = &*(user as *const Io);
        let time = &*time;
        io.process(
            input.cast(),
            output.cast(),
            frames as usize,
            (time.adc, time.current, time.dac),
            status as u32,
            io.now(),
        );
    }
    0
}

type Sent<'py> = (u64, u32, u32, Bound<'py, PyByteArray>, bool);
type Popped<'py> = (
    i64,
    u32,
    (f64, f64, f64),
    f64,
    Bound<'py, PyByteArray>,
    Option<Sent<'py>>,
);

fn samples<'py>(
    py: Python<'py>,
    ring: &Ring<f32>,
    count: usize,
) -> PyResult<Bound<'py, PyByteArray>> {
    PyByteArray::new_with(py, count * size_of::<f32>(), |bytes| {
        ring.pop(count, |i, sample| {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&sample.to_ne_bytes())
        });
        Ok(())
    })
}

fn float32(obj: &Bound<'_, PyAny>) -> PyResult<PyBuffer<f32>> {
    let buffer = PyBuffer::<f32>::get(obj)?;
    if !buffer.is_c_contiguous() {
        return Err(PyValueError::new_err("expected C-contiguous float32"));
    }
    Ok(buffer)
}

#[pyclass(module = "hfmodem.core._dsp")]
struct AudioIo {
    io: Arc<Io>,
    lent: AtomicBool,
}

#[pymethods]
impl AudioIo {
    #[new]
    #[pyo3(signature = (channels_in, channels_out, capacity))]
    fn new(
        py: Python<'_>,
        channels_in: usize,
        channels_out: usize,
        capacity: usize,
    ) -> PyResult<Self> {
        if channels_in == 0 || capacity == 0 {
            return Err(PyValueError::new_err(
                "channels_in and capacity must be positive",
            ));
        }
        // Python's monotonic clock and Instant read one OS clock; the tightest
        // of a few paired reads is the offset between their zeros.
        let monotonic = py.import("time")?.getattr("monotonic")?;
        let mut epoch = (Instant::now(), 0.0, Duration::MAX);
        for _ in 0..5 {
            let before = Instant::now();
            let python: f64 = monotonic.call0()?.extract()?;
            let width = before.elapsed();
            if width < epoch.2 {
                epoch = (before + width / 2, python, width);
            }
        }
        Ok(Self {
            io: Arc::new(Io {
                channels: (channels_in, channels_out),
                frames: AtomicI64::new(0),
                horizon: AtomicI64::new(0),
                dropped: AtomicU64::new(0),
                blocks: Ring::new(capacity / 16),
                capture: Ring::new(capacity),
                sent: Ring::new(capacity),
                armed: AtomicPtr::new(null_mut()),
                cancelled: AtomicU64::new(0),
                spent: Ring::new(256),
                playing: UnsafeCell::new(null_mut()),
                retiring: UnsafeCell::new(null_mut()),
                unsaid: UnsafeCell::new(0),
                epoch: (epoch.0, epoch.1),
                waiter: OnceLock::new(),
            }),
            lent: AtomicBool::new(false),
        })
    }

    /// The address of the PortAudio callback.
    #[getter]
    fn callback(&self) -> usize {
        stream_callback as *const () as usize
    }

    /// The userdata the callback expects, and a share in the state behind it
    /// that outlives this object: a host still calling when Python has let go
    /// calls into live memory. `release` gives the share back.
    fn userdata(&self) -> usize {
        if !self.lent.swap(true, AcqRel) {
            std::mem::forget(self.io.clone());
        }
        Arc::as_ptr(&self.io) as usize
    }

    /// Whether a host holds `userdata`.
    #[getter]
    fn lent(&self) -> bool {
        self.lent.load(Acquire)
    }

    /// The host will not call again: its stream is closed. Never otherwise.
    fn release(&self) {
        if self.lent.swap(false, AcqRel) {
            // SAFETY: the count `userdata` forgot, given back once.
            unsafe { Arc::decrement_strong_count(Arc::as_ptr(&self.io)) };
        }
    }

    /// Frames the device has delivered, whether or not Python has seen them.
    #[getter]
    fn frames(&self) -> i64 {
        self.io.frames.load(Acquire)
    }

    #[getter]
    fn dropped(&self) -> u64 {
        self.io.dropped.load(Relaxed)
    }

    /// Schedule `samples` so its first sample is output frame `at`. False if
    /// that frame has passed: nothing of the burst plays, and what was armed
    /// before it stays armed.
    fn arm(&self, samples: &Bound<'_, PyAny>, at: i64, generation: u64) -> PyResult<bool> {
        let buffer = float32(samples)?;
        let io = &self.io;
        io.reap();
        if at < io.horizon.load(Acquire) {
            return Ok(false);
        }
        let burst = Box::into_raw(Box::new(Burst {
            at,
            generation,
            samples: buffer.to_vec(samples.py())?.into_boxed_slice(),
            fate: AtomicU8::new(PENDING),
            next: null_mut(),
        }));
        let waiting = io.armed.swap(burst, AcqRel);
        // The callback that takes the burst published its horizon before it
        // looked, so it starts no later than the horizon read here, and a
        // frame at or past that is ahead of it. Short of it, because the card
        // moved on since the check above, the first to settle the fate
        // decides. Nothing frees a burst before the next `reap`, which the
        // GIL keeps behind this call.
        let on_time = at >= io.horizon.load(Acquire)
            || unsafe { &(*burst).fate }.compare_exchange(PENDING, LATE, AcqRel, Acquire)
                == Err(TAKEN);
        // SAFETY: the callback takes a burst only by swapping it out of the
        // slot, so one found in the slot was never seen by it.
        unsafe {
            if on_time {
                if !waiting.is_null() {
                    drop(Box::from_raw(waiting));
                }
            } else if io
                .armed
                .compare_exchange(burst, waiting, AcqRel, Acquire)
                .is_ok()
            {
                drop(Box::from_raw(burst));
            } else {
                // The callback has the late burst to retire and left the slot empty.
                io.armed.store(waiting, Release);
            }
        }
        Ok(on_time)
    }

    /// Stop every burst armed with `generation` or an earlier one.
    fn cancel(&self, generation: u64) {
        self.io.cancelled.fetch_max(generation, AcqRel);
        self.io.reap();
    }

    /// Run the callback from Python: a card that is not PortAudio, or a test.
    /// Never while a native stream is calling it.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (n0, input, output, adc, current, dac, flags, now))]
    fn feed(
        &self,
        n0: i64,
        input: &Bound<'_, PyAny>,
        output: Option<&Bound<'_, PyAny>>,
        adc: f64,
        current: f64,
        dac: f64,
        flags: u32,
        now: f64,
    ) -> PyResult<()> {
        let input = float32(input)?;
        let frames = input.item_count() / self.io.channels.0;
        let output = output.map(float32).transpose()?;
        if let Some(output) = &output
            && (output.readonly() || output.item_count() != frames * self.io.channels.1)
        {
            return Err(PyValueError::new_err(
                "output must be writable and match the input",
            ));
        }
        self.io.frames.store(n0, Release);
        // SAFETY: both exports are contiguous float32 of the checked sizes and
        // the GIL keeps any other `feed` out.
        unsafe {
            self.io.process(
                input.buf_ptr().cast(),
                output.as_ref().map_or(null_mut(), |o| o.buf_ptr().cast()),
                frames,
                (adc, current, dac),
                flags,
                now,
            )
        };
        Ok(())
    }

    /// Sleep, without the GIL, until a block is waiting or `timeout` passes.
    fn wait(&self, py: Python<'_>, timeout: f64) -> bool {
        self.io.waiter.get_or_init(thread::current);
        let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
        py.detach(|| {
            loop {
                if self.io.blocks.len() > 0 {
                    return true;
                }
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return false;
                }
                thread::park_timeout(left);
            }
        })
    }

    /// The oldest block: (n0, flags, (adc, current, dac), entered, capture,
    /// sent), where `sent` is (generation, source, offset, samples, done) for a
    /// block the armed burst touched.
    fn pop<'py>(&self, py: Python<'py>) -> PyResult<Option<Popped<'py>>> {
        let io = &self.io;
        if io.blocks.len() == 0 {
            return Ok(None);
        }
        let mut block = Block::default();
        io.blocks.pop(1, |_, popped| block = popped);
        let capture = samples(py, &io.capture, block.frames as usize)?;
        let sent = if block.count > 0 || block.done {
            let played = samples(py, &io.sent, block.count as usize)?;
            Some((
                block.generation,
                block.source,
                block.offset,
                played,
                block.done,
            ))
        } else {
            None
        };
        Ok(Some((
            block.n0,
            block.flags,
            (block.adc, block.current, block.dac),
            block.now,
            capture,
            sent,
        )))
    }
}

/// A synthetic card: a thread that calls a PortAudio callback once a block,
/// loops its output back to its input, and skips every cycle a late callback
/// ran through, as a host does on overload. For tests and benches.
#[pyclass(module = "hfmodem.core._dsp")]
struct AudioCard {
    stop: Arc<AtomicBool>,
    skipped: Arc<AtomicU64>,
    cycles: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

type Callback = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    c_ulong,
    *const TimeInfo,
    c_ulong,
    *mut c_void,
) -> c_int;

#[pymethods]
impl AudioCard {
    /// `latency` is the output-to-input delay in frames, a multiple of `blocksize`.
    #[new]
    fn new(
        callback: usize,
        userdata: usize,
        blocksize: usize,
        rate: f64,
        latency: usize,
    ) -> PyResult<Self> {
        if callback == 0 || blocksize == 0 || !latency.is_multiple_of(blocksize) {
            return Err(PyValueError::new_err(
                "a callback, a block and a whole-block latency",
            ));
        }
        let stop = Arc::new(AtomicBool::new(false));
        let skipped = Arc::new(AtomicU64::new(0));
        let cycles = Arc::new(AtomicU64::new(0));
        let shared = (stop.clone(), skipped.clone(), cycles.clone());
        let thread = thread::spawn(move || {
            let (stop, skipped, cycles) = shared;
            // SAFETY: the caller passed a PaStreamCallback's address.
            let callback: Callback = unsafe { std::mem::transmute(callback) };
            let period = Duration::from_secs_f64(blocksize as f64 / rate);
            let delay = latency / blocksize;
            let mut line = vec![vec![0f32; blocksize]; delay + 1];
            let mut output = vec![0f32; blocksize];
            let (mut cycle, mut flags) = (0u64, 0u32);
            let start = Instant::now();
            let mut due = start;
            while !stop.load(Relaxed) {
                thread::sleep(due.saturating_duration_since(Instant::now()));
                let adc = cycle as f64 * blocksize as f64 / rate;
                let time = TimeInfo {
                    adc,
                    current: adc,
                    dac: adc + latency as f64 / rate,
                };
                let input = &line[cycle as usize % (delay + 1)];
                let entered = Instant::now();
                // SAFETY: mono buffers of one block, as the callback was opened for.
                unsafe {
                    callback(
                        input.as_ptr().cast(),
                        output.as_mut_ptr().cast(),
                        blocksize as c_ulong,
                        &time,
                        flags as c_ulong,
                        userdata as *mut c_void,
                    )
                };
                let missed = (entered.elapsed().as_secs_f64() / period.as_secs_f64()) as u64;
                line[(cycle as usize + delay) % (delay + 1)].copy_from_slice(&output);
                for gone in 1..=missed {
                    line[((cycle + gone) as usize + delay) % (delay + 1)].fill(0.0);
                }
                flags = if missed > 0 { INPUT_OVERFLOW } else { 0 };
                skipped.fetch_add(missed, Relaxed);
                cycle += 1 + missed;
                cycles.store(cycle, Relaxed);
                due = (due + period).max(Instant::now());
            }
        });
        Ok(Self {
            stop,
            skipped,
            cycles,
            thread: Some(thread),
        })
    }

    fn close(&mut self, py: Python<'_>) {
        self.stop.store(true, Relaxed);
        if let Some(thread) = self.thread.take() {
            py.detach(|| thread.join()).ok();
        }
    }

    /// Cycles the card skipped because a callback overran its block.
    #[getter]
    fn skipped(&self) -> u64 {
        self.skipped.load(Relaxed)
    }

    /// Cycles of the card's own clock so far, skipped ones included.
    #[getter]
    fn cycles(&self) -> u64 {
        self.cycles.load(Relaxed)
    }
}

impl Drop for AudioCard {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(thread) = self.thread.take() {
            // The thread calls into its callback's state until it ends, and a
            // Python callback needs the GIL to get there.
            Python::try_attach(|py| py.detach(|| thread.join()));
        }
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(adc_residual_spread, m)?)?;
    m.add_class::<AudioIo>()?;
    m.add_class::<AudioCard>()
}
