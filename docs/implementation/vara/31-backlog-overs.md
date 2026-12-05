<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Backlogged host writes after rate selection

## Cause and change

Normal `_relevel` planning stores per-block capacities in
`_tx_recovery_levels`, also used by NAK recovery. `_queue_wire_payload`
previously treated any such list as a reason to stop coalescing host writes.
After climbing, successive 256-byte OFF writes therefore remained independent
short deliveries. `_queued_rest` correctly stopped at each delivery boundary;
the resulting small fit hints caused downshifts, and each final required a turn
release despite the later backlog.

Commit `8eb51024f368735a5d2f38ac9c7d9ab8df8ae39a` permits coalescing the
unannounced suffix during normal rate planning. The announced prefix is located
using each block's actual record capacity, and retains its bytes and level plan.
Only the suffix is rebuilt at the provisional base capacity. Pending bodies,
announced finals, actual NAK recovery, FILES containers and explicit TX ladders
retain their existing protection. No receiver, fit-code, doubling, acknowledgement
or turn-release rule changes.

## Recorded behavior

The recorded VARA HF exchanges include 58 BW500 level-13 DATA rows,
including full 710-byte frames in `N0CALL-W9SSJ-bw500-counter65536`.
Fit hints describe remaining payload capacity rather than SNR. The recordings
show sustained full frames/doubles followed by a short final.
The `ks-q3-fit-*`, `ks-lim-hold2-1500-*` and September 26 fact
rows are pinned in `test_fit_hint.py`. The recorded Pat gate-3 controls in
`test_host_multiwrite.py` require release after an already announced final,
even when later host bytes are waiting.

This change joins later writes before their delivery is announced; it does not
reinterpret h0 as bad SNR, extend an announced delivery, invent a new wire
packing or suppress the release owed by a final. All existing recording and
replay assertions were retained unchanged.

## Seeded evidence, 2026-12-04

Both identity A-to-B cells use 500 Hz, OFF compression, seed
`00000000000000000000000020261203`, 256-byte host chunks, 4096/8192-byte feeder
watermarks, a 65536-byte native bound, quarter receive gain and a 120-second
observation. The channel, workload, payload hashes and all sample deadlines
match the historical plans.

| Receiver | Before correct bytes / bit/s | After correct bytes / bit/s |
|---|---:|---:|
| Kestrel | 9216 / 614.4 | 12544 / 836.2667 |
| XaraNext | 9472 / 631.4667 | 13015 / 867.6667 |

The frozen four-cell self-pair plan at `25afb7033` was replayed red-first;
its identity cell reproduced the handoff exactly. The mixed baseline is the
retained handoff observation. Trunk `811058af7`, the implementation's parent,
has no Kestrel source changes relative to that baseline pin.

Within the self-pair observation, sender releases decreased from five to two.
After the first required release, overs carry 471, 591, 710, 710, 710, 591 and
569 bytes instead of four separate 256-byte deliveries. A low fit hint at the
end of the protected initial delivery remains intentional. The new delivery
gets its fit hint from the combined suffix.

Both candidate cells have zero integrity failures, blocked feeder stages or
cleanup failures. Maximum host pending is 8192 bytes; maximum native storage
is 8785 bytes self-pair and 8810 bytes mixed. Neither 1 MiB workload completes
within the observation; graceful close still exceeds the 20-second close budget.
Those censored outcomes are retained, without discarding queued data.

The macOS focused run passed 466 tests, with no skips: the new seeded backlog
regression at all three bandwidths, host multiwrite and recovery tests, NAK
repacketization, ACK downshift, recorded fit hints, payload ledger and session
replay. All eight 257-byte bidirectional short-transfer controls also pass
(self/mixed pair, both callers, identity/Watterson-good). Their outcome and
transfer records, including timing and integrity fields, match the historical
rows exactly. Tests and interop cells ran serially at nice 19 with numerical/native
thread caps of one, without devices or air.

## Reproduction artifacts

- Baseline: `/tmp/kestrel-i1-self-red-1204`, original frozen plan and validated
  receipts; the CLI replay requires `--full` because that saved plan carries
  `requires_full_authorization`, despite its smoke workload.
- Candidate: `/tmp/kestrel-i1-green-1204b`, fresh plans, source receipts,
  PCM, journals and results; identity cells
  `b0f54fdb40eeeb803ae30954389bd6da99ecc59c60259c24691c79ab61d5cc27`
  and `6f45888113fc4460efc34de220e0ba71c58bd8ac4b52d597c31c42e93b65911e`.
- Driver: `/tmp/kestrel-i1-candidate-run-1204.py`; harness worktree
  `/tmp/kestrel-i1-harness-1204` at hfinterop `a9aecbbf2a59f31e7be833a099e5cf34a8b3d7c8`,
  with only the Kestrel pin and its separate receipt directory changed.
  Fresh plans retain quarter gain and select the two identity sender cells.
  Source/import/build validation remains enabled; the XaraNext receipt is unchanged.
- Focused test output: `/tmp/kestrel-overs-focused-1204.log`;
  red failure: `/tmp/kestrel-backlog-red.log`.

Disk reservation paused the short-transfer controls after three successful
cells. Byte-identical baseline PCM was replaced with independent APFS clones
of retained historical PCM, after checking both against the artifact receipts;
historical files were not modified. The same smoke plan was resumed through
`cli.py sweep resume`, preserving all completed attempts.

## Limits

This is one sender queue-planning defect. The remaining delivery-boundary
cost leaves the identity rate below the roughly 1101 bit/s peer control.
Actual recovery and pending-final write aggregation remain conservative;
changing those boundaries would need separate recording evidence. No further
packing variants or repeated variants of the same finding were pursued.
Responder turn-request gaps, graceful-drain policy, other throughput channels,
real-time performance and release qualification are outside this change.
