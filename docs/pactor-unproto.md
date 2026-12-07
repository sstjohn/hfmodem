<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Receive-only PACTOR unproto

SafecomLink receives P1 beacons, CQs and broadcasts, plus CRC-valid Robust
Unproto (RUP) beacons. It does not run connected PACTOR or Robust Packet.
Use [console setup](CONSOLE.md) and select USB with the needed receive filter.

```sh
hfmodem console safecomlink monitor
hfmodem console safecomlink monitor --wav capture.wav
```

The first command listens on the current dial. Neither command replies,
connects, transmits or automatically retunes. A supplied frequency or peer
can select a channel once before listening; see [monitoring](console-monitor.md).

| Reception | What is verified | Current limit |
|---|---|---|
| P1 text and envelopes | Packet checks and software receive tests | Application checks remain unverified |
| RUP beacons | Packet CRC; raw 12-byte field retained | Advertised services do not prove reachability |
| General P2/P3/P4 unproto text | Not supported | P2 framing, checksum and text remain unresolved |
| Unproto transmission | Not provided | No production encoder or automatic reply |

The ordinary `pactor monitor` does not enable these subscriptions by default.
The lower-level monitor runner has `--unproto` for additional output and
`--unproto-only` for only these receivers. These are runner flags, not console
flags. Unproto-only input rejects the runner's wide input shape. Prefer the
console's `safecomlink` mode for this workflow.

## Reading results

Repeated adjacent RF copies do not duplicate text. A later identical beacon
can update last-heard information. Fragments separated by transport gaps,
source changes or epoch changes are not joined. Incomplete messages stay
incomplete. Station history is bounded. A station retains its latest P1 and
RUP beacons together, with source, frequency and age.

P1 application checks are labelled unverified even when the packet passes.
RUP retains raw and reserved fields. A blank locator stays blank. X remains
uninterpreted. Advertised services describe the beacon, not a verified service
or an invitation to connect. Offset and SNR are approximate; filtering,
fading and multipath affect them. Synchronous scans are bounded, but neither
sensitivity nor worst-case latency is established.

As of December 5, 2026, retained recordings and software tests support reception.
The integrated receive-only monitor is **not yet flown**. For example, a gap
between P1 fragments leaves a partial message; a later complete beacon can
still update the station. This is a software outcome, not a new RF contact.

[Detailed RUP fields and limits](rup-rx.md) ·
[P1 collector and envelope parser](../packages/hfmodem/hfmodem/shrike/unproto.py) ·
[station view](../packages/hfmodem/hfmodem/shrike/safecomlink.py) ·
[RUP collector](../packages/hfmodem/hfmodem/shrike/rup.py) ·
[runner delivery](../packages/creance/creance/monitor/runners/shrike_runner.py)
