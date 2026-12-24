<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# VARA HF — functional specification

[Implementation constants and public source map](implementation-constants.md)
connects the illustrated explanation to exact table inputs and packet conventions.

This folder specifies the VARA HF waveform, coding, framing, ARQ link layer and
host API in the detail an implementer needs. The **constant data tables** the
waveform depends on — reference sequences, interleave maps, whitener PN,
constellations, OFDM scramble, tone grid rows, pilots and gap cells — are not shipped as data files: the companion implementation
produces them in code, in `hfmodem/kestrel/rx/tablegen.py`, which defines each
table and checks its values against fixed references. Where this folder cites a table by a file name,
the name identifies the table; the generator is where its values come from.

The pseudorandom tables use the publicly documented Visual Basic `Rnd` generator
([Microsoft KB 231847](../../../RELATED-WORK.md)). Each record's stream ends
exactly on the next record's seed.

Coverage is uneven, and the table below says where. Areas marked **partial** are
partial in this document, not approximate in the protocol: where a value is not
fixed here, the text says so at the point it would otherwise appear.

Kestrel supports high speed capable and speed limited links at BW500, BW2300
and BW2750. Its transmit and receive codecs cover the level tables for each
bandwidth. The evidence attached to a particular campaign describes that
campaign’s conditions rather than an implementation speed ceiling.

## Coverage

| Area | Status | Where | Notes |
|------|--------|-------|-------|
| Connect-request (CR) generator and synthesis | **Specified** | [`04 §4.2`](04-frame-block-formats.md) | Closed-form `cr_tones(called)` |
| Connect-response generator and recognizer | **Specified** | [`04 §4.2`](04-frame-block-formats.md) | |
| Connected-ack and answer bursts | **Specified** | [`04 §4.2C`](04-frame-block-formats.md) | 11 two-tone symbols on a fixed 4-symbol preamble, the other seven seeded by a callsign; 8-symbol answers whose frame index is a level step |
| MFSK burst physical layer (tone→freq, stride, WOLA, preambles) | **Specified** | [`04 §4.2.1`](04-frame-block-formats.md) | One grid at all three bandwidths; the payload alphabet is the bandwidth's [`04 §4.2.3`](04-frame-block-formats.md) |
| CRC-16/GENIBUS (seed and frame CRC) | **Specified** | [`03 §3.4`](03-coding.md) | poly 0x1021, init/xorout 0xFFFF, no reflection |
| Connect handshake sequence | **Specified** | [`05 §5.3`](05-arq-session-state-machine.md) | CR → response → link-setup (OFDM) → connected-ack |
| BW2300 base-level physical layer | **Specified** | [`01 §2300`](01-physical-layer.md) | 512-sample one-hot index modulation, bins 9..24 |
| DATA coding chain, every level | **Specified** | [`03 §3.0–3.4`](03-coding.md), [`03 §3.7`](03-coding.md) | frame → whiten → turbo(13,15) → group puncture → stage-1 gather → the family's cells |
| Handshake tone vectors (CR / response) | **Specified** | [`04 §4.2.4a`](04-frame-block-formats.md) | Numeric payload bins for K7ABC/W2XYZ/BBBB2/AAAA1/CCCC3 |
| SSID / trailing-digit callsign rule (MFSK hash input) | **Specified**; hyphenated form open | [`04 §4.2.3`](04-frame-block-formats.md) | Full ASCII string hashed; the literal `-N` SSID form is not fixed here |
| BW500 (L4) data-path coding (whitener / interleave / turbo / CRC) | **Specified** | [`03 §3.6`](03-coding.md) | |
| BW2300 base-level receive demodulation | **Specified** | [`01 §2300`](01-physical-layer.md), [`03 §3.5.3`](03-coding.md), [`04 §4.2A`](04-frame-block-formats.md) | Recovers the caller callsign through the rec3 DATA chain |
| Caller-frame (link-setup) byte layout | **Specified** | [`04 §4.2A`](04-frame-block-formats.md) | 92-byte container; caller call 6-bit packed at the frame start, SSID in `body[5]`, 2-byte BE CRC; high speed capable caller `body[7] = 0x81`, ask `06` |
| Host-API command and notification map | **Specified** | [`07`](07-host-api-mapping.md) | |
| ARQ state machine and timing (500 Hz) | **Specified** | [`05`](05-arq-session-state-machine.md) | Stop-and-wait; ~85 ms turnaround; gear-shift direction |
| 500 Hz DATA coding and constellation | **Specified (L3–13)** | [`03 §3.6`](03-coding.md), [`03 §3.7`](03-coding.md) | L4 via the 2-subband (1350/1650 Hz, H=512) model; L5–6 tone, L7–13 OFDM |
| Gear-shift | **Specified as observed**; observed SN thresholds partial | [`06 §6.2–6.5`](06-speed-gearshift.md), [`04 §4.2C`](04-frame-block-formats.md) | The receiver drives by its answer's frame index; start 4–6 by the confirm; kestrel's own policy stated as ours |
| Speed levels 5–17, all bandwidths | **Specified**; validated on recordings across the level tables; RF validation is limited to named sessions and rates | [`01 §1.0`](01-physical-layer.md), [`06 §6.1c`](06-speed-gearshift.md) | Tone and OFDM families; every row decodes byte-exact off high speed capable recordings |
| Session lead stream | **Specified** | [`01 §1.1`](01-physical-layer.md) | One `Rnd` stream per station per session, keyed to the caller; per-over draw counts |
| 2750 Hz base level | **Specified** | [`01 §2750`](01-physical-layer.md) | BW2300 record 3's index law on a 20-bin comb — the same 395 draws, coding chain and 92-byte frame |
| 2750 Hz MFSK alphabet and handshake pair | **Specified** | [`04 §4.2.2`](04-frame-block-formats.md), [`05 §5.3.6`](05-arq-session-state-machine.md) | 84 carriers on bins 22..105, base 22 with six values of the first draw; the request rides the BW2300 alphabet in a state of its own. One recorded session |

## Document map

| Document | Covers |
|----------|--------|
| [`01-physical-layer.md`](01-physical-layer.md) | The three waveform families: symbol geometry, carrier layout, cell values, leads and burst structure, per bandwidth |
| [`02-preamble-sync.md`](02-preamble-sync.md) | Burst detection, preamble structure, timing and frequency acquisition |
| [`03-coding.md`](03-coding.md) | Whitening, FEC, interleaving, CRC — the bits between frame and cell |
| [`04-frame-block-formats.md`](04-frame-block-formats.md) | Frame containers, field layouts, callsign encoding, handshake vectors |
| [`05-arq-session-state-machine.md`](05-arq-session-state-machine.md) | Link states, transitions, turnaround and session timing |
| [`06-speed-gearshift.md`](06-speed-gearshift.md) | Per-level tables at every bandwidth, the observed gear-shift, and kestrel's policy |
| [`07-host-api-mapping.md`](07-host-api-mapping.md) | The TCP host interface: commands, notifications, transport |
| [`08-compression.md`](08-compression.md) | The payload compression codec |
| [`20-peer-turn-measurements.md`](20-peer-turn-measurements.md) | What the caller keys during the peer's turn |
| [`21-data-answer-recovery.md`](21-data-answer-recovery.md) | Measured DATA ACK/NAK detection and state-query recovery after missing feedback |
| [`22-turnaround-capture.md`](../../implementation/vara/22-turnaround-capture.md) | Monitored transmit-end detection without waiting for codec DC settling |
| [`23-nak-repacketization.md`](23-nak-repacketization.md) | Solicited NAK recovery with smaller frames and exact byte preservation |
| [`24-lower-record-recovery.md`](../../implementation/vara/24-lower-record-recovery.md) | Lost intermediate and final answers after qualified rate changes |
| [`25-recovery-diagnostics.md`](../../implementation/vara/25-recovery-diagnostics.md) | Query phases, matched replies and pending-byte ownership in recovery logs |
| [`26-data-rejection-naks.md`](26-data-rejection-naks.md) | Direct and queried DATA NACKs requiring a one-record-lower retry |
| [`27-nak-scan-deadline.md`](../../implementation/vara/27-nak-scan-deadline.md) | Scheduling the next receive scan at a partially received NACK tail |
| [`28-short-final-nak-retry.md`](../../implementation/vara/28-short-final-nak-retry.md) | Lower-rate retry after a missing short-final DATA frame |
| [`29-low-level-data-nacks.md`](../../implementation/vara/29-low-level-data-nacks.md) | Distinguishing eight-symbol ACK/NACK tails and recovery through host levels 1–4 |
| [`30-connect-speed-negotiation.md`](30-connect-speed-negotiation.md) | Connect responses select the setup speed |
| [`31-backlog-overs.md`](../../implementation/vara/31-backlog-overs.md) | Backlogged host writes after rate selection |
| [`32-post-grant-ask-u1.md`](../../implementation/vara/32-post-grant-ask-u1.md) | Reserving the caller's poll window after a turn grant |
| [`evidence/`](evidence/README.md) | The measurements the speed levels 5–17 were closed from
| `hfmodem/kestrel/rx/tablegen.py` (companion implementation) | The constant data tables the waveform depends on — regenerated in code, byte-exact, with how each is known |
