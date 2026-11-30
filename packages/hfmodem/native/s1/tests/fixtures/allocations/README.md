<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# S1b B3a allocation inventory, 2026-11-22

`trunk.json` is the engine as B3a found it (588cbed81), and `b3a.json` is the engine after the conversion. Both are `hfmodem-s1a allocations --sites` output over the three generated S1a fixtures at `fixed-kind-k-v2`, from a shared and a rebuilt pass of each. They were built in release with LTO and one codegen unit, plus line tables (`CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`) so that each allocation resolves to a site:

```
hfmodem-s1a allocations --fixture <irs> --fixture <iss> --fixture <empty> --data <s1-data> --sites --out <file>
```

`passes` holds, for each fixture and mode, every metered call by call and request kind: how many calls there were, and the allocations and bytes they made on their own thread. `sites` names each allocation by its innermost frame in this tree and its nearest caller at another line. Each site has its allocations and frees by call and kind ("outside" means outside any metered call, which covers the pool's vectors freed when the receiver drops), its largest allocation, and the most it held live at once. LTO folds identical code, so a few line attributions name a neighbouring function; the counts are exact.

Each pass starts from forgotten FFT plans, and the Hann caches hash with fixed keys, so the counts depend neither on pass order nor on the run. `trunk.json` predates both, with FFT plans carried from pass to pass in fixture order. `tests/allocations.rs` checks that the fixtures allocate exactly the counts in `b3a.json`, call by call and kind by kind, so a new site, or one that goes away, fails the test until this table is measured again.

| Pass | Trunk | B3a |
|---|---|---|
| empty/rebuilt | 577,727 | 755 |
| empty/shared | 577,935 | 755 |
| irs/rebuilt | 651,084 | 637 |
| irs/shared | 651,504 | 638 |
| iss/rebuilt | 212,956 | 676 |
| iss/shared | 213,077 | 677 |
| sites | 176 | 30 |

## What is left, and why

The engine allocates on the served path only in these places. All of them happen during warm-up or are rare:

- **The pool's first use.** A receiver starts with an empty pool. The first read of each shape allocates its vectors, and fresh vectors are rounded to a power of two. The first return of each element type also creates that type's free list (`work.rs`), and a kept Hann bank cache grows once to the largest support it has served (`p1_hann.rs`). Packet memory's soft values, lane copies and combine trials are leases too, so the copies a lane, a snapshot and a proposal hold are first allocated as memory fills (`p1_memory.rs`). After warm-up, a read no larger than an earlier one allocates nothing (`a_read_shaped_like_an_earlier_one_allocates_nothing`). Workspaces are not yet sized from the request bounds and touched at construction, so lease exhaustion cannot yet fail `Capacity`. That would need a per-site capacity bound derived from the request bounds; it is deferred.
- **FFT plans and twiddle tables** (`spectral.rs`). These are built on a cache miss, and the live limits (S1b §2.3) evict them, so acquire, timing and rolling reads build them again. They stay timed, counted work, as the design keeps them.
- **The Hann arena's evicted-key set** (`banks.rs`). It rehashes into a larger table when tombstones fill it: 4 allocations of 671,752 bytes in profile reads. Bounding it would change when the set forgets, and so would change `hann_blocks_rebuilt` against trunk.
- **Decoded connects** (`p1_connect.rs`). The public `Connect` holds `String` fields, so each decode allocates one pair of strings, as does a call-B CRC hit.

These are not exercised by the fixtures, so they are unmeasured rather than zero: commit, clear and restore beside a held snapshot (`memory_changes_beside_a_held_snapshot_allocate_nothing` measures them at zero), the call scan's search, kernel-fault and `Capacity` tails, and trial-recording reads.
