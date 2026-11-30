// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! The coordinator's wait for its threads before the origin (S1b design
//! §3.1): a thread that panics before it is ready is reported, while another
//! thread still holds its sender, and the coordinator does not wait forever.
use std::{sync::mpsc, thread, time::Duration};

use hfmodem_s1b::{
    platform::Waiter,
    runner::{Announce, gather},
};

#[test]
fn a_thread_that_panics_before_it_is_ready_is_reported_not_awaited() {
    let (tx, rx) = mpsc::channel();
    // The other thread announces and stays alive, its sender with it.
    let waiter = Waiter::new().unwrap();
    Announce::new("callback", tx.clone()).ready(waiter.waker());
    let keep = tx.clone();
    let panicked = thread::spawn(move || {
        let _announce = Announce::new("prepare", tx);
        panic!("construction failed");
    });
    assert!(panicked.join().is_err());
    let (done_tx, done_rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = done_tx.send(gather(&rx, 2).map(|w| w.len()));
    });
    let got = done_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("the coordinator waited on a thread that will never be ready");
    assert_eq!(got, Err("prepare failed before the origin".to_string()));
    drop(keep);
}
