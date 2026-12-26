<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Backlogged host writes after rate selection

## Queue rule

Host writes that arrive while a delivery is waiting join its unannounced suffix.
Successive 256-byte writes with compression OFF go out as full overs, not as one
short delivery each, and the fit hint comes from the combined suffix.

`_relevel` stores per-block capacities in `_tx_recovery_levels`, which NAK recovery
also uses. The announced prefix is located using each block's actual record capacity,
and keeps its bytes and level plan. Only the suffix is rebuilt, at the provisional
base capacity. Pending bodies, announced finals, actual NAK recovery, FILES containers
and explicit TX ladders keep their protection. An already announced delivery is never
extended, and the turn release that a final owes is always sent.

A fit hint of 6 names no end: more is queued than any level's remainder can say.
On a wide high-speed link, bytes written behind such a frame extend its
delivery. A named remainder, a recovery and a BW500 link keep the protected
prefix described above.

## Recorded behavior

The recorded VARA HF exchanges include 58 BW500 level-13 DATA rows,
including full 710-byte frames in `N0CALL-W9SSJ-bw500-counter65536`.
Fit hints describe remaining payload capacity rather than SNR. The recordings
show sustained full frames/doubles followed by a short final.
The `ks-q3-fit-*`, `ks-lim-hold2-1500-*` and September 26 fact
rows are pinned in `test_fit_hint.py`. The recorded Pat gate-3 controls in
`test_host_multiwrite.py` require release after an already announced final,
even when later host bytes are waiting.

## Seeded measurement, 2026-12-04

A to B at 500 Hz, compression OFF, 256-byte host chunks, 4096/8192-byte feeder
watermarks, a 65536-byte native bound, quarter receive gain, a clean channel and a
120-second observation:

| Receiver | Correct bytes | bit/s |
|---|---:|---:|
| Kestrel | 12544 | 836.3 |
| XaraNext | 13015 | 867.7 |

After the first required release, overs carry 471, 591, 710, 710, 710, 591 and
569 bytes. A low fit hint at the end of the protected initial delivery is
intentional. There are no integrity failures.

The seeded backlog regression runs at all three bandwidths, with the host multiwrite,
recovery, NAK repacketization, ACK downshift, fit-hint and session-replay tests.

## Limits

The boundary between deliveries costs throughput: a peer control reaches about
1101 bit/s on the same channel. Recovery and pending-final writes are not joined.
