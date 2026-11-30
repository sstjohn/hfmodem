// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! OS clocks, the counting allocator and the platform facts a receipt records
//! (S1 design §5.2, §5.4): the crate's only unsafe module.
#![allow(unsafe_code)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    backtrace::Backtrace,
    cell::{Cell, RefCell},
    collections::HashMap,
    ffi::CStr,
    sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
};

#[cfg(target_os = "linux")]
use std::fs;

fn clock(id: libc::clockid_t) -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid timespec for the call to fill.
    let r = unsafe { libc::clock_gettime(id, &mut t) };
    assert_eq!(r, 0, "clock_gettime({id}) failed");
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

/// CPU time of the calling thread, `CLOCK_THREAD_CPUTIME_ID`.
pub fn thread_cpu_ns() -> u64 {
    clock(libc::CLOCK_THREAD_CPUTIME_ID)
}

pub fn monotonic_ns() -> u64 {
    clock(libc::CLOCK_MONOTONIC)
}

/// User plus system CPU of the process, `getrusage(RUSAGE_SELF)`.
pub fn process_cpu_ns() -> u64 {
    // SAFETY: an all-zero rusage is a valid value for getrusage to overwrite.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `u` is a valid rusage for the call to fill.
    let r = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    assert_eq!(r, 0, "getrusage failed");
    let us = |t: libc::timeval| t.tv_sec as u64 * 1_000_000 + t.tv_usec as u64;
    (us(u.ru_utime) + us(u.ru_stime)) * 1000
}

/// Threads in this process: `/proc/self/status` on Linux, `proc_pidinfo` on macOS.
#[cfg(target_os = "linux")]
pub fn threads() -> Option<u32> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|l| l.strip_prefix("Threads:"))?
        .trim()
        .parse()
        .ok()
}

#[cfg(target_os = "macos")]
pub fn threads() -> Option<u32> {
    // SAFETY: an all-zero proc_taskinfo is a valid value for the call to overwrite.
    let mut info: libc::proc_taskinfo = unsafe { std::mem::zeroed() };
    let size = size_of::<libc::proc_taskinfo>() as libc::c_int;
    // SAFETY: the buffer is a proc_taskinfo of exactly `size` bytes.
    let n = unsafe {
        libc::proc_pidinfo(
            libc::getpid(),
            libc::PROC_PIDTASKINFO,
            0,
            (&raw mut info).cast(),
            size,
        )
    };
    (n == size).then(|| info.pti_threadnum as u32)
}

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

/// The system allocator, counting every allocation and reallocation; the
/// binary installs it as its global allocator. While [`trace`] is on, it also
/// files each one this thread makes inside a [`label`] under its site.
pub struct Counting;

fn count(bytes: usize) {
    ALLOCATIONS.fetch_add(1, Relaxed);
    ALLOCATED_BYTES.fetch_add(bytes as u64, Relaxed);
    let (n, b) = THREAD.get();
    THREAD.set((n + 1, b + bytes as u64));
}

// SAFETY: every method forwards to `System` unchanged and only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc` is passed on.
        let p = unsafe { System.alloc(layout) };
        allocated(p, layout.size(), None);
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as `alloc`.
        let p = unsafe { System.alloc_zeroed(layout) };
        allocated(p, layout.size(), None);
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        freed(ptr);
        // SAFETY: as `alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: as `alloc`.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        allocated(p, new_size, Some(ptr));
        p
    }
}

/// The tracer's own allocations are neither counted nor traced.
fn allocated(p: *mut u8, bytes: usize, moved: Option<*mut u8>) {
    if INSIDE.get() {
        return;
    }
    count(bytes);
    if TRACING.load(Relaxed) {
        tracing(|t| {
            if let Some(old) = moved {
                t.free(old as usize);
            }
            t.alloc(p as usize, bytes);
        });
    }
}

fn freed(p: *mut u8) {
    if !INSIDE.get() && TRACING.load(Relaxed) {
        tracing(|t| t.free(p as usize));
    }
}

static TRACING: AtomicBool = AtomicBool::new(false);

thread_local! {
    static INSIDE: Cell<bool> = const { Cell::new(false) };
    static LABEL: Cell<Option<Label>> = const { Cell::new(None) };
    static THREAD: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    static TRACE: RefCell<Trace> = RefCell::new(Trace::default());
}

/// What the thread is doing: the harness call and its job.
pub type Label = (&'static str, u32);

/// Names the metered call this thread's allocations belong to until the
/// guard drops, unwinding included; outside one, allocations are not traced.
pub fn label(l: Label) -> Labelled {
    LABEL.set(Some(l));
    Labelled(())
}

pub struct Labelled(());

impl Drop for Labelled {
    fn drop(&mut self) {
        LABEL.set(None);
    }
}

fn tracing(f: impl FnOnce(&mut Trace)) {
    INSIDE.set(true);
    let _ = TRACE.try_with(|t| f(&mut t.borrow_mut()));
    INSIDE.set(false);
}

/// One site's allocations and frees, by the label current at each.
#[derive(Clone, Debug, Default)]
pub struct Site {
    pub allocations: HashMap<Label, Allocations>,
    pub frees: HashMap<Label, u64>,
    pub largest: u64,
    pub live: u64,
    pub live_max: u64,
}

#[derive(Default)]
struct Trace {
    site_of: Option<fn(&str) -> String>,
    stacks: HashMap<Box<[usize]>, usize>,
    names: HashMap<String, usize>,
    sites: Vec<(String, Site)>,
    live: HashMap<usize, usize>,
}

impl Trace {
    fn alloc(&mut self, p: usize, bytes: usize) {
        let (Some(label), Some(site_of)) = (LABEL.get(), self.site_of) else {
            return;
        };
        let mut frames = [std::ptr::null_mut(); 64];
        // SAFETY: `frames` has room for the 64 return addresses asked for.
        let n = unsafe { libc::backtrace(frames.as_mut_ptr(), 64) };
        let stack: Box<[usize]> = frames[..n.max(0) as usize]
            .iter()
            .map(|&f| f as usize)
            .collect();
        let i = match self.stacks.get(&stack) {
            Some(&i) => i,
            None => {
                // Capture takes std's backtrace lock inside the allocator, so an
                // allocation made while another thread holds that lock to print a
                // backtrace would deadlock. The harness traces on its one thread.
                let name = site_of(&Backtrace::force_capture().to_string());
                let next = self.sites.len();
                let i = *self.names.entry(name.clone()).or_insert(next);
                if i == next {
                    self.sites.push((name, Site::default()));
                }
                self.stacks.insert(stack, i);
                i
            }
        };
        let site = &mut self.sites[i].1;
        let a = site.allocations.entry(label).or_default();
        a.count += 1;
        a.bytes += bytes as u64;
        site.largest = site.largest.max(bytes as u64);
        site.live += 1;
        site.live_max = site.live_max.max(site.live);
        self.live.insert(p, i);
    }

    fn free(&mut self, p: usize) {
        if let Some(i) = self.live.remove(&p) {
            let site = &mut self.sites[i].1;
            site.live -= 1;
            *site
                .frees
                .entry(LABEL.get().unwrap_or(("", 0)))
                .or_default() += 1;
        }
    }
}

/// Starts filing this thread's labelled allocations by site, each new stack
/// named by `site_of` from its resolved backtrace; `None` stops. Returns the
/// sites filed since the last start.
pub fn trace(site_of: Option<fn(&str) -> String>) -> Vec<(String, Site)> {
    let mut sites = Vec::new();
    tracing(|t| {
        sites = std::mem::take(t).sites;
        t.site_of = site_of;
    });
    TRACING.store(site_of.is_some(), Relaxed);
    sites
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Allocations {
    pub count: u64,
    pub bytes: u64,
}

impl Allocations {
    pub fn since(self, earlier: Self) -> Self {
        Self {
            count: self.count - earlier.count,
            bytes: self.bytes - earlier.bytes,
        }
    }
}

/// Totals since start; zero unless [`Counting`] is the global allocator.
pub fn allocations() -> Allocations {
    Allocations {
        count: ALLOCATIONS.load(Relaxed),
        bytes: ALLOCATED_BYTES.load(Relaxed),
    }
}

/// This thread's totals since it started, so a metered call counts only its own.
pub fn thread_allocations() -> Allocations {
    let (count, bytes) = THREAD.get();
    Allocations { count, bytes }
}

/// This process's nice value.
pub fn nice() -> Option<i32> {
    // SAFETY: getpriority reads only its arguments; errno disambiguates -1.
    unsafe {
        *errno() = 0;
        let n = libc::getpriority(libc::PRIO_PROCESS, 0);
        (n != -1 || *errno() == 0).then_some(n)
    }
}

#[cfg(target_os = "linux")]
unsafe fn errno() -> *mut libc::c_int {
    // SAFETY: the thread's errno location is always valid.
    unsafe { libc::__errno_location() }
}

#[cfg(target_os = "macos")]
unsafe fn errno() -> *mut libc::c_int {
    // SAFETY: the thread's errno location is always valid.
    unsafe { libc::__error() }
}

/// The 1, 5 and 15 minute load averages.
pub fn load() -> Option<[f64; 3]> {
    let mut l = [0.0f64; 3];
    // SAFETY: `l` has room for the three samples requested.
    let n = unsafe { libc::getloadavg(l.as_mut_ptr(), 3) };
    (n == 3).then_some(l)
}

fn uname(field: fn(&libc::utsname) -> &[libc::c_char]) -> String {
    // SAFETY: an all-zero utsname is a valid value for uname to overwrite.
    let mut u: libc::utsname = unsafe { std::mem::zeroed() };
    // SAFETY: `u` is a valid utsname for the call to fill.
    if unsafe { libc::uname(&mut u) } != 0 {
        return String::new();
    }
    // SAFETY: uname NUL-terminates every field.
    unsafe { CStr::from_ptr(field(&u).as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// `uname -m`.
pub fn machine() -> String {
    uname(|u| &u.machine)
}

/// `uname -n`.
pub fn host() -> String {
    uname(|u| &u.nodename)
}

pub fn online_cpus() -> Option<u32> {
    // SAFETY: sysconf reads only its argument.
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    u32::try_from(n).ok()
}

/// What the host says about its CPU: model, frequency and governor where readable.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cpu {
    pub model: Option<String>,
    pub frequency_khz: Option<u64>,
    pub governor: Option<String>,
    /// CPUs this process may run on; `None` where the host has no such call.
    pub affinity: Option<Vec<u32>>,
}

#[cfg(target_os = "linux")]
pub fn cpu() -> Cpu {
    let sys = |f: &str| {
        fs::read_to_string(format!("/sys/devices/system/cpu/cpu0/cpufreq/{f}"))
            .ok()
            .map(|s| s.trim().to_owned())
    };
    let info = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let field = |k: &str| {
        info.lines()
            .find(|l| l.split(':').next().is_some_and(|n| n.trim() == k))
            .and_then(|l| l.split_once(':'))
            .map(|(_, v)| v.trim().to_owned())
    };
    // SAFETY: an all-zero cpu_set_t is the empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `set` is a cpu_set_t of the size passed.
    let r = unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) };
    let affinity = (r == 0).then(|| {
        (0..libc::CPU_SETSIZE as usize)
            // SAFETY: every index is below CPU_SETSIZE.
            .filter(|&i| unsafe { libc::CPU_ISSET(i, &set) })
            .map(|i| i as u32)
            .collect()
    });
    Cpu {
        model: field("model name")
            .or_else(|| field("Model"))
            .or_else(|| field("CPU part").map(|p| format!("CPU part {p}"))),
        frequency_khz: sys("scaling_cur_freq").and_then(|s| s.parse().ok()),
        governor: sys("scaling_governor"),
        affinity,
    }
}

#[cfg(target_os = "macos")]
pub fn cpu() -> Cpu {
    fn sysctl(name: &CStr) -> Option<Vec<u8>> {
        let mut len = 0usize;
        // SAFETY: a null buffer asks only for the length.
        let r = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                std::ptr::null_mut(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if r != 0 {
            return None;
        }
        let mut buf = vec![0u8; len];
        // SAFETY: `buf` holds `len` bytes.
        let r = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (r == 0).then(|| {
            buf.truncate(len);
            buf
        })
    }
    let model = sysctl(c"machdep.cpu.brand_string").map(|b| {
        CStr::from_bytes_until_nul(&b)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    });
    let frequency_khz = sysctl(c"hw.cpufrequency")
        .and_then(|b| Some(u64::from_ne_bytes(b.try_into().ok()?) / 1000));
    Cpu {
        model,
        frequency_khz,
        governor: None,
        affinity: None,
    }
}
