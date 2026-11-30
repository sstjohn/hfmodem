// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The paced runner's OS boundary (S1b design §3.1): the host clock, the
//! absolute-deadline wait and its wake, the store-before-clock read and the
//! thread facts a receipt records. The crate's only unsafe module.
#![allow(unsafe_code)]

use std::{
    io,
    sync::{
        Arc,
        atomic::{Ordering, fence},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wake {
    Woken,
    Deadline,
}

/// What one thread ran as: read back, never requested (§3.1 asks for none).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreadFacts {
    pub tid: u64,
    pub policy: &'static str,
    pub priority: i32,
    pub nice: Option<i32>,
}

fn check(r: libc::c_int, what: &str) -> io::Result<libc::c_int> {
    if r < 0 {
        let e = io::Error::last_os_error();
        return Err(io::Error::new(e.kind(), format!("{what}: {e}")));
    }
    Ok(r)
}

/// Host time read after every store this thread made before the call:
/// a publication's release store linearizes it, and the stamp follows it
/// (§3.2). The fence orders the stores against later memory accesses, but a
/// counter read is not one, so each architecture also serializes the read
/// itself: `isb` on aarch64 (the counter is otherwise read speculatively
/// early), `lfence` on x86-64 (ahead of `rdtsc`). Both asm blocks are
/// compiler barriers too.
pub fn clock_after_stores() -> i64 {
    fence(Ordering::SeqCst);
    // SAFETY: a barrier instruction; it touches no memory or register state.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("isb", options(nostack, preserves_flags))
    };
    // SAFETY: as above.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!("lfence", options(nostack, preserves_flags))
    };
    now_ns()
}

pub fn thread_facts() -> ThreadFacts {
    let mut policy = 0;
    // SAFETY: an all-zero sched_param is a valid value for the call to overwrite.
    let mut param: libc::sched_param = unsafe { std::mem::zeroed() };
    // SAFETY: both out-parameters are valid for the call to fill.
    let r = unsafe { libc::pthread_getschedparam(libc::pthread_self(), &mut policy, &mut param) };
    let policy = match (r, policy) {
        (0, libc::SCHED_OTHER) => "other",
        (0, libc::SCHED_FIFO) => "fifo",
        (0, libc::SCHED_RR) => "rr",
        _ => "unknown",
    };
    ThreadFacts {
        tid: tid(),
        policy,
        priority: param.sched_priority,
        nice: thread_nice(),
    }
}

// libc marks its Mach bindings deprecated in favour of the mach2 crate; this
// boundary keeps to the one OS crate S1 already reviewed.
#[cfg(target_os = "macos")]
#[allow(deprecated)]
mod os {
    use super::*;
    use std::{ptr, sync::OnceLock};

    const USER: usize = 1;
    const TIMER: usize = 2;

    fn timebase() -> (u128, u128) {
        static BASE: OnceLock<(u128, u128)> = OnceLock::new();
        *BASE.get_or_init(|| {
            let mut t = libc::mach_timebase_info { numer: 0, denom: 0 };
            // SAFETY: `t` is valid for the call to fill.
            let r = unsafe { libc::mach_timebase_info(&mut t) };
            assert!(r == 0 && t.numer > 0 && t.denom > 0, "mach_timebase_info");
            (u128::from(t.numer), u128::from(t.denom))
        })
    }

    /// Mach absolute time, the clock kqueue's `NOTE_MACHTIME` timer waits on.
    pub fn now_ns() -> i64 {
        let (n, d) = timebase();
        // SAFETY: no arguments; reads the system counter.
        let t = unsafe { libc::mach_absolute_time() };
        (u128::from(t) * n / d) as i64
    }

    /// Rounded up, so a deadline never fires before its nanosecond.
    fn to_mach(ns: i64) -> u64 {
        let (n, d) = timebase();
        (ns.max(0) as u128 * d).div_ceil(n) as u64
    }

    fn event(ident: usize, filter: i16, flags: u16, fflags: u32, data: isize) -> libc::kevent {
        libc::kevent {
            ident,
            filter,
            flags,
            fflags,
            data,
            udata: ptr::null_mut(),
        }
    }

    pub struct Fds(libc::c_int);

    impl Drop for Fds {
        fn drop(&mut self) {
            // SAFETY: the descriptor is ours and closed once.
            unsafe { libc::close(self.0) };
        }
    }

    impl Fds {
        pub fn new() -> io::Result<Self> {
            // SAFETY: no arguments.
            let kq = Self(check(unsafe { libc::kqueue() }, "kqueue")?);
            kq.change(&[event(
                USER,
                libc::EVFILT_USER,
                libc::EV_ADD | libc::EV_CLEAR,
                0,
                0,
            )])?;
            Ok(kq)
        }

        fn change(&self, changes: &[libc::kevent]) -> io::Result<()> {
            // SAFETY: `changes` is a valid slice of its length; no events out.
            let r = unsafe {
                libc::kevent(
                    self.0,
                    changes.as_ptr(),
                    changes.len() as libc::c_int,
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                )
            };
            check(r, "kevent").map(drop)
        }

        /// One event, or none by `timeout`; `None` blocks.
        fn next(&self, timeout: Option<libc::timespec>) -> io::Result<Option<usize>> {
            let mut out = event(0, 0, 0, 0, 0);
            loop {
                let t = timeout.as_ref().map_or(ptr::null(), |t| t as *const _);
                // SAFETY: `out` is valid for one event and `t` null or a timespec.
                let r = unsafe { libc::kevent(self.0, ptr::null(), 0, &mut out, 1, t) };
                match check(r, "kevent") {
                    Ok(0) => return Ok(None),
                    Ok(_) => return Ok(Some(out.ident)),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
        }

        pub fn wake(&self) {
            let trigger = event(USER, libc::EVFILT_USER, 0, libc::NOTE_TRIGGER, 0);
            self.change(&[trigger]).expect("EVFILT_USER trigger");
        }

        pub fn arm(&self) {
            let zero = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            while self.next(Some(zero)).expect("kevent").is_some() {}
        }

        pub fn wait(&self, deadline_ns: Option<i64>) -> Wake {
            if let Some(d) = deadline_ns {
                let timer = event(
                    TIMER,
                    libc::EVFILT_TIMER,
                    libc::EV_ADD | libc::EV_ONESHOT,
                    libc::NOTE_ABSOLUTE | libc::NOTE_MACHTIME,
                    to_mach(d) as isize,
                );
                self.change(&[timer]).expect("EVFILT_TIMER");
            }
            match self.next(None).expect("kevent") {
                Some(USER) => Wake::Woken,
                _ => Wake::Deadline,
            }
        }
    }

    pub fn tid() -> u64 {
        let mut id = 0;
        // SAFETY: the calling thread, and `id` is valid to fill.
        unsafe { libc::pthread_threadid_np(libc::pthread_self(), &mut id) };
        id
    }

    /// macOS has one nice per process.
    pub fn thread_nice() -> Option<i32> {
        hfmodem_s1::meter::nice()
    }

    /// An integer sysctl, which macOS gives as 4 bytes (`hw.nperflevels`,
    /// `hw.perflevel0.l2cachesize`) or 8 (`hw.l2cachesize`).
    fn sysctl_int(name: &str) -> Option<u64> {
        let name = std::ffi::CString::new(name).ok()?;
        let mut buf = [0u8; 8];
        let mut len = buf.len();
        // SAFETY: `buf` and `len` are valid for the call to fill, and no new value is set.
        let r = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                ptr::null_mut(),
                0,
            )
        };
        match (r, len) {
            (0, 4) => Some(u64::from(u32::from_ne_bytes(buf[..4].try_into().unwrap()))),
            (0, 8) => Some(u64::from_ne_bytes(buf)),
            _ => None,
        }
    }

    /// Every performance level's L2: `hw.l2cachesize` names one cluster only.
    pub fn l2_sizes() -> Vec<u64> {
        let levels = sysctl_int("hw.nperflevels").unwrap_or(0);
        (0..levels)
            .filter_map(|n| sysctl_int(&format!("hw.perflevel{n}.l2cachesize")))
            .chain(sysctl_int("hw.l2cachesize"))
            .collect()
    }
}

#[cfg(target_os = "linux")]
mod os {
    use super::*;

    fn clock(id: libc::clockid_t) -> i64 {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `t` is a valid timespec for the call to fill.
        let r = unsafe { libc::clock_gettime(id, &mut t) };
        assert_eq!(r, 0, "clock_gettime");
        t.tv_sec * 1_000_000_000 + t.tv_nsec
    }

    /// `CLOCK_MONOTONIC`, the clock the timerfd waits on.
    pub fn now_ns() -> i64 {
        clock(libc::CLOCK_MONOTONIC)
    }

    pub struct Fds {
        event: libc::c_int,
        timer: libc::c_int,
    }

    impl Drop for Fds {
        fn drop(&mut self) {
            // SAFETY: both descriptors are ours and closed once.
            unsafe {
                libc::close(self.event);
                libc::close(self.timer);
            }
        }
    }

    impl Fds {
        pub fn new() -> io::Result<Self> {
            let flags = libc::EFD_NONBLOCK | libc::EFD_CLOEXEC;
            // SAFETY: plain flags.
            let event = check(unsafe { libc::eventfd(0, flags) }, "eventfd")?;
            let flags = libc::TFD_NONBLOCK | libc::TFD_CLOEXEC;
            // SAFETY: plain flags.
            let timer = unsafe { libc::timerfd_create(libc::CLOCK_MONOTONIC, flags) };
            if timer < 0 {
                let e = io::Error::last_os_error();
                // SAFETY: ours, closed once.
                unsafe { libc::close(event) };
                return Err(e);
            }
            Ok(Self { event, timer })
        }

        fn drain(fd: libc::c_int) {
            let mut v = 0u64;
            // SAFETY: an 8-byte buffer for an eventfd or timerfd count.
            while unsafe { libc::read(fd, (&raw mut v).cast(), 8) } == 8 {}
        }

        pub fn wake(&self) {
            // SAFETY: our eventfd.
            let r = unsafe { libc::eventfd_write(self.event, 1) };
            assert_eq!(r, 0, "eventfd_write");
        }

        pub fn arm(&self) {
            Self::drain(self.event);
            Self::drain(self.timer);
        }

        pub fn wait(&self, deadline_ns: Option<i64>) -> Wake {
            // Zero disarms a timerfd, so a past deadline is the earliest instant.
            let at = deadline_ns.map_or(0, |d| d.max(1));
            let spec = libc::itimerspec {
                it_interval: libc::timespec {
                    tv_sec: 0,
                    tv_nsec: 0,
                },
                it_value: libc::timespec {
                    tv_sec: at / 1_000_000_000,
                    tv_nsec: at % 1_000_000_000,
                },
            };
            // SAFETY: our timerfd and a valid itimerspec; no old value wanted.
            let r = unsafe {
                libc::timerfd_settime(
                    self.timer,
                    libc::TFD_TIMER_ABSTIME,
                    &spec,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(r, 0, "timerfd_settime");
            let mut fds = [
                libc::pollfd {
                    fd: self.event,
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: self.timer,
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            loop {
                // SAFETY: two valid pollfds.
                let r = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
                if r > 0 {
                    break;
                }
                let e = io::Error::last_os_error();
                assert_eq!(e.kind(), io::ErrorKind::Interrupted, "poll: {e}");
            }
            if fds[0].revents & libc::POLLIN != 0 {
                Self::drain(self.event);
                Wake::Woken
            } else {
                Self::drain(self.timer);
                Wake::Deadline
            }
        }
    }

    pub fn tid() -> u64 {
        // SAFETY: no arguments.
        unsafe { libc::gettid() as u64 }
    }

    /// A Linux thread has its own nice; -1 is a nice, so errno decides.
    pub fn thread_nice() -> Option<i32> {
        // SAFETY: errno is this thread's.
        unsafe { *libc::__errno_location() = 0 };
        // SAFETY: a priority query of this thread.
        let n = unsafe { libc::getpriority(libc::PRIO_PROCESS, tid() as libc::id_t) };
        (io::Error::last_os_error().raw_os_error() == Some(0)).then_some(n)
    }

    /// Every CPU's level-2 cache, from sysfs.
    pub fn l2_sizes() -> Vec<u64> {
        let mut out = Vec::new();
        let Ok(cpus) = std::fs::read_dir("/sys/devices/system/cpu") else {
            return out;
        };
        for cpu in cpus.flatten() {
            let Ok(indexes) = std::fs::read_dir(cpu.path().join("cache")) else {
                continue;
            };
            for index in indexes.flatten() {
                let read = |f: &str| std::fs::read_to_string(index.path().join(f)).ok();
                if read("level").as_deref().map(str::trim) != Some("2") {
                    continue;
                }
                let size = read("size").unwrap_or_default();
                let size = size.trim();
                let (digits, scale) = match size.strip_suffix('K') {
                    Some(d) => (d, 1 << 10),
                    None => match size.strip_suffix('M') {
                        Some(d) => (d, 1 << 20),
                        None => (size, 1),
                    },
                };
                out.extend(digits.parse::<u64>().ok().map(|n| n * scale));
            }
        }
        out
    }
}

/// Every L2 the host reports, one per performance level or CPU.
pub fn l2_sizes() -> Vec<u64> {
    os::l2_sizes()
}

/// The sweep where the host reports no L2, as a VM without sysfs cache
/// entries may.
pub const SWEEP_FALLBACK: u64 = 64 << 20;

/// The cache sweep's size: twice the largest L2 any CPU the thread could run
/// on has, or 64 MiB where the host names none (S1b design §8).
pub fn sweep_bytes() -> usize {
    let largest = l2_sizes().into_iter().max().unwrap_or(0);
    let bytes = if largest == 0 {
        SWEEP_FALLBACK
    } else {
        2 * largest
    };
    bytes as usize
}

use os::{thread_nice, tid};

/// Host monotonic nanoseconds, the clock every wait is against.
pub fn now_ns() -> i64 {
    os::now_ns()
}

/// One thread's wait: an absolute host-time deadline or a wake, whichever
/// is first (S0's nearest-deadline families). Wakes coalesce, so a wait
/// owes its caller a recheck of everything it waits for.
pub struct Waiter(Arc<os::Fds>);

/// Wakes one `Waiter`, from any thread.
#[derive(Clone)]
pub struct Waker(Arc<os::Fds>);

impl Waiter {
    pub fn new() -> io::Result<Self> {
        os::Fds::new().map(|f| Self(Arc::new(f)))
    }

    pub fn waker(&self) -> Waker {
        Waker(Arc::clone(&self.0))
    }

    /// Takes any wake already posted, without blocking: the arm of
    /// arm, recheck, wait.
    pub fn arm(&self) {
        self.0.arm()
    }

    pub fn wait(&self, deadline_ns: Option<i64>) -> Wake {
        self.0.wait(deadline_ns)
    }
}

impl Waker {
    pub fn wake(&self) {
        self.0.wake()
    }
}
