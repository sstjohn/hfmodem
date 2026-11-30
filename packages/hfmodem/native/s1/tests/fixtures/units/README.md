<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# S1b unit inventory, 2026-11-22

These are development numbers only. They were measured at nice 19 while other work ran on the Mac (load 13–15). They are not B4's quiet-window evidence, not an R16 bound, and not a Mac-to-R16 scale.

`macos.json` (Apple M5 Max) and `hfmodem-ci.json` (the Lima aarch64 guest on the same Mac) are `hfmodem-s1a units` output from 28d26f949, before its rebase onto c1d39c113, which changed no engine or `s1/src` file. The fixtures are named by id; their local directories were dropped from both files after measurement. `macos.json` records `git_dirty: true`: the only uncommitted change was this README's text, committed with the two files. The build is release with LTO and one codegen unit, with all six thread caps at 1:

```
hfmodem-s1a units --fixture <irs> --fixture <iss> --fixture <empty> --data <s1-data> --repeat 5 --out <host>.json
```

**What a repeat runs.** Every pass in a repeat starts with the thread's FFT plans and tables forgotten (`FftCache::forget`, `"passes": "cold"`), so cold plan costs recur. The harness stays on its one thread. First-touch of memory the allocator reuses stays warm, so fresh-process runs remain part of the derivation. Each repeat runs:

- **Units:** every fixture, shared and rebuilt, at `one-poll-v1`, one driver poll per step. The step's thread CPU and wall time are filed by kind and by the checkpoint the poll ended at. The poll that delivers the verdict is filed as `terminal`. Each row in `units` is one such unit.
- **Trial units:** a shared pass that records trial rows. Its units go to `trial_units`.
- **Whole steps:** whole steps under `fixed-kind-k-v2`, cold.
- **Cleanup:** `cancel` and `reset` with each kind's longest read in flight, at 1/16 to 15/16 of its polls.

**Maxima.** `cpu_max_ns` is the largest over every repeat. `cpu_recurring_ns` is the smallest of the five per-repeat maxima. Because the workload is deterministic, a real cost, cold or warm, shows up in every repeat. A stall from outside the thread shows up in one.

**Policy.** k = ⌊1 ms ÷ the kind's largest recurring unit⌋, taken over these runs:

- warm inventories, two per host;
- three fresh-process single-repeat runs on macOS from review;
- a cold three-repeat run on macOS.

The other half of the 2 ms is left for development noise. `fixed-kind-k-v1` came from the warm runs alone. Its profile, grid and acquire k were too large once cold costs were counted, so `fixed-kind-k-v2` replaces it.

| Kind | Largest in the derivation, ns (run) | k (v1 → v2) | macOS largest recurring here | k × it | macOS whole step, recurring |
|---|---|---|---|---|---|
| rolling | 128,209 (warm guest) | 7 | 76 µs (terminal) | 0.53 ms | 120 µs |
| packet | 61,750 (warm guest) | 16 | 29 µs (`p1_decision.rs:53`) | 0.46 ms | 79 µs |
| profile | 179,500 (fresh process) | 6 → 5 | 139 µs (one Hann block) | 0.69 ms | 143 µs |
| control | 39,709 (warm guest) | 25 | 14 µs (terminal) | 0.35 ms | 47 µs |
| timing | 23,459 (warm guest) | 42 | 10 µs (FFT subplan) | 0.42 ms | 73 µs |
| grid | 24,208 (fresh process) | 70 → 41 | 16 µs (terminal) | 0.66 ms | 62 µs |
| acquire | 28,084 (fresh process) | 56 → 35 | 19 µs (FFT subplan) | 0.67 ms | 193 µs |

**Cleanup.** Cancel or reset with a read in flight takes 65 µs recurring on macOS and 75–78 µs in the guest. Dispatch is S1's charge: p99.9 1.1 µs on macOS and 0.8 µs in the guest.

**The guest does not admit v2 at this load.** k × its largest recurring unit is:

| Kind | Guest unit | Polls per repeat | Guest recurring | macOS, same unit | k × guest recurring |
|---|---|---|---|---|---|
| rolling | `p2_markers.rs:139` | 2.0 million | 368 µs | 17 µs | 2.6 ms |
| packet | `p1_tones.rs:781` | 313k | 79 µs | 14 µs | 1.3 ms |
| timing | `banks.rs:330` | 5k | 35 µs | 10 µs | 1.5 ms |

The worst failure sits on the most frequent checkpoint, at 22 times the Mac's cost. That fits a thread clock that counts the time the host deschedules the guest, rather than cold cost, which sits on rare units. The other two run at 4–6 times the Mac's cost. The guest's other four kinds admit v2, and its whole steps stay at or under 373 µs recurring.

`s1/tests/inventory.rs` checks that both files measured v2 and that no step passed k polls. It checks the 1 ms rule on macOS only, the timing authority until real-time-capable Linux hardware is measured.

**Not exercised.** The kernel-fault and `Capacity` tails, and a trial-recording read at its row cap, do not occur in these fixtures. They are unmeasured, not zero.
