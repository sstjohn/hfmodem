// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! Packet trial rows (design §4.2), recorded while a `PreparedRx` read that
//! asked for them runs, into storage its receiver owns and lends for the
//! read. Otherwise nothing records, and the kernels run exactly as before.

use std::cell::RefCell;

use super::work;
use crate::boundary::{CandidateKey, TRIAL_ROWS_MAX, TRIAL_UNCONSUMED, TrialRow, TrialSelection};

thread_local! {
    static ROWS: RefCell<Option<Vec<TrialRow>>> = const { RefCell::new(None) };
}

pub(crate) const OVER: &str = "trial rows exceed their cap";

/// Rows a poll touches at a time while ordering, offsetting or copying them.
const CHUNK: usize = 128;

/// One read's rows, installed as they stand for one poll of it.
pub(crate) struct Resumed<'a> {
    rows: &'a mut Option<Vec<TrialRow>>,
    caller: Option<Vec<TrialRow>>,
}

/// Lends `rows` to the kernels a poll runs, without clearing them, and on
/// every exit, unwinding included, takes them back and restores the caller's.
pub(crate) fn resume(rows: &mut Option<Vec<TrialRow>>) -> Resumed<'_> {
    let caller = ROWS.replace(rows.take());
    Resumed { rows, caller }
}

impl Drop for Resumed<'_> {
    fn drop(&mut self) {
        *self.rows = ROWS.replace(self.caller.take());
    }
}

/// Lends `rows`, cleared, to the reads `f` runs, and takes them back.
#[cfg(test)]
pub(crate) fn recording<T>(rows: &mut Vec<TrialRow>, f: impl FnOnce() -> T) -> T {
    rows.clear();
    let mut lent = Some(std::mem::take(rows));
    let out = {
        let _lent = resume(&mut lent);
        f()
    };
    *rows = lent.unwrap();
    out
}

/// The rows lent to this poll, empty when none are.
pub(crate) fn rows<T>(f: impl FnOnce(&[TrialRow]) -> T) -> T {
    ROWS.with_borrow(|r| f(r.as_deref().unwrap_or_default()))
}

pub(crate) fn active() -> bool {
    ROWS.with_borrow(Option::is_some)
}

pub(crate) fn len() -> usize {
    ROWS.with_borrow(|r| r.as_ref().map_or(0, Vec::len))
}

pub(crate) fn push(
    key: CandidateKey,
    reasons: u8,
    selection: TrialSelection,
) -> Result<(), &'static str> {
    ROWS.with_borrow_mut(|r| match r {
        Some(rows) if rows.len() == TRIAL_ROWS_MAX.min(rows.capacity()) => Err(OVER),
        Some(rows) => {
            rows.push(TrialRow {
                key,
                reasons,
                selection,
            });
            Ok(())
        }
        None => Ok(()),
    })
}

/// `f` on the lent rows `range` covers, under one borrow that ends with it.
fn with_rows<T>(range: std::ops::Range<usize>, f: impl FnOnce(&mut [TrialRow]) -> T) -> T {
    ROWS.with_borrow_mut(|r| f(&mut r.as_mut().unwrap()[range]))
}

/// Rows from `from` on put in the reference's order: batch (baud), pass,
/// polarity, onset, row. Each key names one candidate, so the order is total
/// and a stable merge through private copies gives the order a sort in place
/// did, 128 rows a poll.
pub(crate) async fn order_from(from: usize) {
    let n = len().saturating_sub(from);
    if n < 2 {
        return;
    }
    let key = |t: &TrialRow| {
        let k = t.key;
        (k.baud, k.pass, k.polarity, k.onset, k.start)
    };
    let mut a = Vec::with_capacity(n);
    while a.len() < n {
        let at = from + a.len();
        with_rows(at..(at + CHUNK).min(from + n), |rows| {
            a.extend_from_slice(rows)
        });
        work::split().await;
    }
    let mut b = Vec::with_capacity(n);
    let mut width = 1;
    while width < n {
        b.clear();
        for lo in (0..n).step_by(2 * width) {
            let mid = (lo + width).min(n);
            let hi = (mid + width).min(n);
            let (mut i, mut j) = (lo, mid);
            while i < mid || j < hi {
                if j == hi || (i < mid && key(&a[i]) <= key(&a[j])) {
                    b.push(a[i]);
                    i += 1;
                } else {
                    b.push(a[j]);
                    j += 1;
                }
                if b.len() % CHUNK == 0 {
                    work::split().await;
                }
            }
        }
        std::mem::swap(&mut a, &mut b);
        width *= 2;
    }
    debug_assert!(a.windows(2).all(|w| key(&w[0]) < key(&w[1])));
    for (c, sorted) in a.chunks(CHUNK).enumerate() {
        let at = from + c * CHUNK;
        with_rows(at..at + sorted.len(), |rows| rows.copy_from_slice(sorted));
        work::split().await;
    }
}

/// Rows from `from` on read a window starting `by` into the request.
pub(crate) async fn offset(from: usize, by: i64) {
    let end = len();
    for at in (from..end).step_by(CHUNK) {
        with_rows(at..(at + CHUNK).min(end), |rows| {
            rows.iter_mut().for_each(|t| t.key.start += by)
        });
        work::split().await;
    }
}

/// The rows from `from` on again, as `pass` never enumerated.
pub(crate) async fn unconsumed(from: usize, pass: u8) -> Result<(), &'static str> {
    let Some((end, capacity)) = ROWS.with_borrow(|r| r.as_ref().map(|r| (r.len(), r.capacity())))
    else {
        return Ok(());
    };
    if end + (end - from) > TRIAL_ROWS_MAX.min(capacity) {
        return Err(OVER);
    }
    for at in (from..end).step_by(CHUNK) {
        ROWS.with_borrow_mut(|r| {
            let rows = r.as_mut().unwrap();
            for i in at..(at + CHUNK).min(end) {
                let key = CandidateKey {
                    pass,
                    ..rows[i].key
                };
                rows.push(TrialRow {
                    key,
                    reasons: TRIAL_UNCONSUMED,
                    selection: TrialSelection::Rejected,
                });
            }
        });
        work::split().await;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panicking_poll_hands_its_rows_back() {
        let key = CandidateKey {
            pass: 0,
            baud: 100,
            onset: 0,
            polarity: 0,
            start: 0,
        };
        let mut rows = Some(Vec::with_capacity(8));
        {
            let _poll = resume(&mut rows);
            push(key, 0, TrialSelection::Selected).unwrap();
        }
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _poll = resume(&mut rows);
            push(key, 0, TrialSelection::Rejected).unwrap();
            panic!("a read gave up");
        }));
        assert!(unwound.is_err());
        assert!(!active());
        let rows = rows.unwrap();
        assert_eq!((rows.len(), rows.capacity()), (2, 8));
    }
}
