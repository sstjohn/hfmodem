// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

use std::{
    any::{Any, TypeId},
    cell::RefCell,
    future::Future,
    pin::Pin,
    task::{Context as PollContext, Poll, Waker},
};

thread_local! {
    static UNIT_END: std::cell::Cell<Option<(&'static str, u32)>> = const { std::cell::Cell::new(None) };
}

pub fn unit_end() -> Option<(&'static str, u32)> {
    UNIT_END.get()
}
pub fn set_unit_end(end: (&'static str, u32)) {
    UNIT_END.set(Some(end));
}
pub fn reset_unit() {
    UNIT_END.set(None);
}

thread_local! {
    static LIVE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static BOUNDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
pub struct LiveScope(u8, bool);
impl LiveScope {
    pub fn enter() -> Self {
        Self::select(true)
    }
    pub fn select(live: bool) -> Self {
        Self::with_mode(if live { 1 } else { 2 })
    }
    pub fn with_mode(mode: u8) -> Self {
        Self(LIVE.replace(mode), BOUNDED.replace(true))
    }
}
impl Drop for LiveScope {
    fn drop(&mut self) {
        LIVE.set(self.0);
        BOUNDED.set(self.1);
    }
}
pub fn is_bounded() -> bool {
    BOUNDED.get()
}

pub fn is_live() -> bool {
    LIVE.get() == 1
}
pub fn is_plain() -> bool {
    LIVE.get() == 2
}

pub const STAGES: [&str; 7] = [
    "tones",
    "hann_d",
    "grid",
    "rolling_flush",
    "packets",
    "rendering",
    "other",
];
thread_local! {
    static STAGE: std::cell::Cell<usize> = const { std::cell::Cell::new(6) };
}
pub fn stage() -> usize {
    STAGE.get()
}
pub fn set_stage(stage: usize) {
    STAGE.set(stage);
}
pub async fn enter_stage(stage: usize) {
    set_stage(stage);
    checkpoint().await;
}

/// One resumable read's stage and last checkpoint, which live in the thread
/// only while one of its polls runs (S1b design §2.4).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PollState {
    pub(crate) stage: usize,
    pub(crate) unit_end: Option<(&'static str, u32)>,
}

impl Default for PollState {
    fn default() -> Self {
        Self {
            stage: STAGES.len() - 1,
            unit_end: None,
        }
    }
}

/// Installs `state` with live, bounded mode for one poll, and hands the
/// caller's own back on every exit, unwinding included.
pub(crate) struct PollScope<'a> {
    state: &'a mut PollState,
    caller: PollState,
    _live: LiveScope,
}

impl<'a> PollScope<'a> {
    pub(crate) fn enter(state: &'a mut PollState) -> Self {
        let caller = PollState {
            stage: STAGE.replace(state.stage),
            unit_end: UNIT_END.replace(state.unit_end),
        };
        Self {
            state,
            caller,
            _live: LiveScope::enter(),
        }
    }
}

impl Drop for PollScope<'_> {
    fn drop(&mut self) {
        self.state.stage = STAGE.replace(self.caller.stage);
        self.state.unit_end = UNIT_END.replace(self.caller.unit_end);
    }
}

thread_local! {
    static RESUMABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the polls of a resumable read: a kernel run to completion inside
/// one would hide its checkpoints from the read's yields (S1b design §2.2).
pub(crate) struct Resumable(bool);

impl Resumable {
    pub(crate) fn enter() -> Self {
        Self(RESUMABLE.replace(true))
    }
}

impl Drop for Resumable {
    fn drop(&mut self) {
        RESUMABLE.set(self.0);
    }
}

#[track_caller]
pub(crate) fn assert_not_resumable(what: &str) {
    assert!(!RESUMABLE.get(), "{what} entered inside a resumable poll");
}

thread_local! {
    static UNIT_OBSERVER: std::cell::Cell<Option<fn(usize)>> = const { std::cell::Cell::new(None) };
}
/// Called with the current stage after every unit a `PreparedRx` call runs,
/// so a harness can attribute CPU to stages (S1 design §5.2 `--spans`).
pub fn observe_units(observer: Option<fn(usize)>) {
    UNIT_OBSERVER.set(observer);
}
pub(crate) fn unit_done() {
    if let Some(observe) = UNIT_OBSERVER.get() {
        observe(STAGE.get());
    }
}

thread_local! {
    static SPLITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Marks the poll in progress as one that ends inside what S1a ran as a
/// single unit, so a read's unit count keeps S1a's meaning (S1b design §2.3).
pub(crate) fn within_unit() {
    SPLITS.set(SPLITS.get() + 1);
}

/// Polls marked [`within_unit`] on this thread so far.
pub(crate) fn splits() -> u64 {
    SPLITS.get()
}

pub struct Checkpoint {
    passed: bool,
    within_unit: bool,
    at: &'static std::panic::Location<'static>,
}

impl Future for Checkpoint {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _: &mut PollContext<'_>) -> Poll<()> {
        if self.passed {
            Poll::Ready(())
        } else {
            self.passed = true;
            UNIT_END.set(Some((self.at.file(), self.at.line())));
            if self.within_unit {
                within_unit();
            }
            Poll::Pending
        }
    }
}

#[track_caller]
pub fn checkpoint() -> Checkpoint {
    Checkpoint {
        passed: false,
        within_unit: false,
        at: std::panic::Location::caller(),
    }
}

/// A checkpoint that bounds work S1a ran as one unit: the poll it ends is
/// a step's to group but not a unit of its own.
#[track_caller]
pub fn split() -> Checkpoint {
    Checkpoint {
        passed: false,
        within_unit: true,
        at: std::panic::Location::caller(),
    }
}

#[track_caller]
pub fn complete<F: Future>(future: F) -> F::Output {
    assert_not_resumable("work::complete");
    let mut future = std::pin::pin!(future);
    let mut ctx = PollContext::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut ctx) {
            return value;
        }
    }
}

/// Vectors a receiver's reads lease and give back with their capacity, by
/// element type, so a read past the first of its shape allocates nothing
/// (S1b design §2.3, B3a). Installed in the thread only while one of the
/// receiver's polls runs; outside one, a lease is an ordinary vector.
pub(crate) struct Pool {
    free: Lists,
    kept: Lists,
    bytes: usize,
}

/// One free list per type, found by scanning: a map's nodes would split, and
/// allocate, in an order that depends on each build's type IDs.
struct Lists(Vec<(TypeId, Box<dyn Any>)>);

/// Element types a receiver's kernels lease, with room to spare.
const TYPES: usize = 128;

impl Lists {
    fn get_mut(&mut self, id: TypeId) -> Option<&mut Box<dyn Any>> {
        self.0.iter_mut().find(|(t, _)| *t == id).map(|(_, l)| l)
    }

    fn or_insert_with(
        &mut self,
        id: TypeId,
        new: impl FnOnce() -> Box<dyn Any>,
    ) -> &mut Box<dyn Any> {
        match self.0.iter().position(|(t, _)| *t == id) {
            Some(i) => &mut self.0[i].1,
            None => {
                self.0.push((id, new()));
                &mut self.0.last_mut().unwrap().1
            }
        }
    }
}

impl Default for Pool {
    fn default() -> Self {
        Self {
            free: Lists(Vec::with_capacity(TYPES)),
            kept: Lists(Vec::with_capacity(TYPES)),
            bytes: 0,
        }
    }
}

/// Free vectors of one element type.
type Free<T> = Vec<Vec<T>>;

/// The free vectors a pool keeps of one element type.
const FREE: usize = 256;

impl Pool {
    /// Bytes its free vectors own, which is all of them while no read runs.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

thread_local! {
    static POOL: RefCell<Option<Pool>> = const { RefCell::new(None) };
}

/// Lends `pool` to the polls a scope spans and takes it back on every exit,
/// unwinding included.
/// A pool already lent (`None`) stays where it is, so lending nests.
pub(crate) struct Pooled<'a> {
    pool: &'a mut Option<Pool>,
    caller: Option<Option<Pool>>,
}

pub(crate) fn pooled(pool: &mut Option<Pool>) -> Pooled<'_> {
    let caller = pool.is_some().then(|| POOL.replace(pool.take()));
    Pooled { pool, caller }
}

impl Drop for Pooled<'_> {
    fn drop(&mut self) {
        if let Some(caller) = self.caller.take() {
            *self.pool = POOL.replace(caller);
        }
    }
}

/// A vector leased from the pool installed when it was made: it dereferences
/// to its `Vec` and goes back, emptied with its capacity, when dropped.
pub struct Lease<T: 'static>(Vec<T>);

/// An empty vector of at least `capacity`: the pool's smallest that fits, or
/// a new one, which a pool rounds up to a power of two so reads of similar
/// sizes share vectors. A vector too small stays in the pool: growing it
/// would copy its old bytes.
pub fn lease<T: 'static>(capacity: usize) -> Lease<T> {
    Lease(take(capacity, false))
}

/// A pooled vector of `capacity`, at least or (`exact`) precisely.
fn take<T: 'static>(capacity: usize, exact: bool) -> Vec<T> {
    let taken = POOL
        .try_with(|p| {
            let mut p = p.borrow_mut();
            let pool = p.as_mut()?;
            let fits = pool.free.get_mut(TypeId::of::<T>()).and_then(|free| {
                let free = free.downcast_mut::<Free<T>>().unwrap();
                let (i, _) = free
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.capacity() == capacity || !exact && v.capacity() > capacity)
                    .min_by_key(|(_, v)| v.capacity())?;
                Some(free.swap_remove(i))
            });
            pool.bytes -= fits.as_ref().map_or(0, |v| v.capacity() * size_of::<T>());
            Some(fits.unwrap_or_else(|| match capacity {
                0 => Vec::new(),
                n if exact => Vec::with_capacity(n),
                n => Vec::with_capacity(n.next_power_of_two()),
            }))
        })
        .ok()
        .flatten();
    taken.unwrap_or_else(|| Vec::with_capacity(capacity))
}

/// `values` in a leased vector.
pub fn leased<T: 'static>(values: impl IntoIterator<Item = T>) -> Lease<T> {
    let values = values.into_iter();
    let mut out = lease(values.size_hint().0);
    out.extend(values);
    out
}

impl<T: 'static> Lease<T> {
    /// The vector, which no longer goes back to the pool.
    pub fn into_vec(mut self) -> Vec<T> {
        std::mem::take(&mut self.0)
    }
}

impl<T: 'static> FromIterator<T> for Lease<T> {
    fn from_iter<I: IntoIterator<Item = T>>(values: I) -> Self {
        leased(values)
    }
}

impl<T: 'static> From<Vec<T>> for Lease<T> {
    /// Adopts `v`, which goes to the pool when dropped.
    fn from(v: Vec<T>) -> Self {
        Self(v)
    }
}

impl<T: 'static> Drop for Lease<T> {
    fn drop(&mut self) {
        if self.0.capacity() == 0 {
            return;
        }
        // Elements drop first, so a lease inside one goes back before this does.
        self.0.clear();
        let mut v = std::mem::take(&mut self.0);
        let _ = POOL.try_with(|p| {
            let mut p = p.borrow_mut();
            let Some(pool) = p.as_mut() else { return };
            let free = pool.free.or_insert_with(TypeId::of::<T>(), || {
                Box::new(Free::<T>::with_capacity(FREE))
            });
            let free = free.downcast_mut::<Free<T>>().unwrap();
            if free.len() == FREE {
                // A full list keeps its largest.
                let (i, smallest) = free
                    .iter_mut()
                    .enumerate()
                    .min_by_key(|(_, f)| f.capacity())
                    .unwrap();
                if smallest.capacity() >= v.capacity() {
                    return;
                }
                pool.bytes -= smallest.capacity() * size_of::<T>();
                free.swap_remove(i);
            }
            pool.bytes += v.capacity() * size_of::<T>();
            free.push(std::mem::take(&mut v));
        });
    }
}

impl<T: 'static> Default for Lease<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T: 'static> std::ops::Deref for Lease<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}

impl<T: 'static> std::ops::DerefMut for Lease<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.0
    }
}

impl<T: Clone + 'static> Clone for Lease<T> {
    fn clone(&self) -> Self {
        let mut out = lease(self.len());
        out.extend_from_slice(self);
        out
    }
}

impl<T: std::fmt::Debug + 'static> std::fmt::Debug for Lease<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl<T: PartialEq + 'static> PartialEq for Lease<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<'a, T: 'static> IntoIterator for &'a Lease<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a, T: 'static> IntoIterator for &'a mut Lease<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut()
    }
}

/// Storage a read keeps whole between reads, such as a cache with its index:
/// `reuse` empties it and keeps its capacity.
pub trait Reuse: Default + 'static {
    fn reuse(&mut self);
}

/// A [`Reuse`] value from the pool installed when it was made, going back
/// emptied when dropped.
pub struct Kept<T: Reuse>(Option<T>);

pub fn kept<T: Reuse>() -> Kept<T> {
    let taken = POOL
        .try_with(|p| {
            let mut p = p.borrow_mut();
            let free = p.as_mut()?.kept.get_mut(TypeId::of::<T>())?;
            free.downcast_mut::<Vec<T>>().unwrap().pop()
        })
        .ok()
        .flatten();
    Kept(Some(taken.unwrap_or_default()))
}

impl<T: Reuse> Drop for Kept<T> {
    fn drop(&mut self) {
        let mut value = self.0.take().unwrap();
        value.reuse();
        let _ = POOL.try_with(|p| {
            let mut p = p.borrow_mut();
            let Some(pool) = p.as_mut() else { return };
            let free = pool.kept.or_insert_with(TypeId::of::<T>(), || {
                Box::new(Vec::<T>::with_capacity(FREE))
            });
            let free = free.downcast_mut::<Vec<T>>().unwrap();
            if free.len() < FREE {
                free.push(value);
            }
        });
    }
}

impl<T: Reuse> std::ops::Deref for Kept<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.0.as_ref().unwrap()
    }
}

impl<T: Reuse> std::ops::DerefMut for Kept<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.0.as_mut().unwrap()
    }
}

/// Reserve once, then bound conversion/copy/initialization independently of input size.
pub async fn collect<T: 'static, I: Iterator<Item = T>>(iter: I) -> Lease<T> {
    let (lo, hi) = iter.size_hint();
    let mut values = lease(hi.unwrap_or(lo));
    for value in iter {
        values.push(value);
        if values.len() % (4096 / size_of::<T>().max(1)).clamp(1, 128) == 0 {
            checkpoint().await;
        }
    }
    checkpoint().await;
    values
}

/// Preparation for scratch arrays: commit first-touch pages in bounded units.
pub async fn prepared_capacity<T: Copy + Default + 'static>(length: usize) -> Lease<T> {
    let mut values = lease(length);
    let chunk = (4096 / size_of::<T>().max(1)).clamp(1, 128);
    while values.len() < length {
        let end = (values.len() + chunk).min(length);
        while values.len() < end {
            values.push(T::default());
            // Prevent zero-page elision; every future output page is committed.
            *std::hint::black_box(values.last_mut().unwrap()) = T::default();
        }
        checkpoint().await;
    }
    values.clear();
    values
}

pub async fn filter_collect<T: 'static, I: Iterator<Item = T>, P: FnMut(&T) -> bool>(
    iter: I,
    mut keep: P,
) -> Lease<T> {
    let (lo, hi) = iter.size_hint();
    let mut values = lease(hi.unwrap_or(lo));
    for (i, value) in iter.enumerate() {
        if keep(&value) {
            values.push(value);
        }
        if i % 128 == 127 {
            checkpoint().await;
        }
    }
    checkpoint().await;
    values
}

/// Variable-size traces grow by moving bounded chunks, never by reallocating
/// and copying the accumulated trace inside an indivisible unit.
pub async fn push<T: 'static>(values: &mut Vec<T>, value: T) {
    if values.len() == values.capacity() {
        let capacity = values.len().saturating_mul(2).max(16);
        // Exactly as trunk grew it: the growth checkpoints fall at the same lengths.
        let mut old = Lease::from(std::mem::replace(values, take(capacity, true)));
        for item in old.drain(..) {
            values.push(item);
            if values.len() % (4096 / size_of::<T>().max(1)).clamp(1, 128) == 0 {
                checkpoint().await;
            }
        }
        checkpoint().await;
    }
    values.push(value);
}

pub async fn reverse<T>(values: &mut [T]) {
    let n = values.len();
    for i in 0..n / 2 {
        values.swap(i, n - 1 - i);
        if i % 128 == 127 {
            checkpoint().await;
        }
    }
    checkpoint().await;
}

/// Stable bottom-up merge; neither a merge nor its copy back is an unbounded unit.
pub async fn sort<T: Clone + 'static, F: Fn(&T, &T) -> std::cmp::Ordering>(
    values: &mut [T],
    cmp: F,
) {
    let mut scratch = collect(values.iter().cloned()).await;
    let mut width = 1;
    while width < values.len() {
        for lo in (0..values.len()).step_by(2 * width) {
            let mid = (lo + width).min(values.len());
            let hi = (mid + width).min(values.len());
            let (mut a, mut b) = (lo, mid);
            for i in lo..hi {
                let take_a = b == hi || (a < mid && cmp(&values[a], &values[b]).is_le());
                scratch[i] = if take_a {
                    let v = values[a].clone();
                    a += 1;
                    v
                } else {
                    let v = values[b].clone();
                    b += 1;
                    v
                };
                if i % 128 == 127 {
                    checkpoint().await;
                }
            }
        }
        for (out, input) in values.chunks_mut(128).zip(scratch.chunks(128)) {
            out.clone_from_slice(input);
            checkpoint().await;
        }
        width *= 2;
    }
}
