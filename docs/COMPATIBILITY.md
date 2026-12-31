<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
<!-- Generated from hfmodem/compat.toml. -->
# Which modems hfmodem works with on the air

Find compatible versions by mode. Last checked on 2026-12-30.

**Worked with** lists releases that exchanged traffic with hfmodem on the **air** or the **bench**.
**Not reported** means no peer release is on record.
**Newest release** may include versions that have yet to exchange traffic with hfmodem.

## Modes

| Mode | hfmodem speaks | Compatible with | Worked with | Newest release |
|---|---|---|---|---|
| Data2G | protocol 1 | every 1.x release | air · not reported, 1.0.0 | 1.0.1 |
| Aether HF | link version 13 | link version 13 | bench · 0.3.0-beta.24 / air · not reported | 0.3.0-beta.37 |
| Mercury | as 1.9.28 | 1.9.28 and 1.9.29 | air · not reported | 1.9.29 |
| Ion HF | as 0.1.0-beta.1 | 2450 Hz links | bench · not reported | 0.1.0-beta.1 |
| MODEM73 | 2.5.0 | HF ROBUST, MFSK and OFDM through QAM16 | not reported | not known |
| VARA HF | as 4.9.0 | no version on the air | air · not reported | 4.9.3 |
| ARDOP | ARDOP 1 | any ARDOP 1 station | bench · ardopcf (not reported) / air · not reported | ardopcf 1.0.4.1.3 |
| ARDOP Burst | field test 626 | field test 626 and earlier tests | air · not reported | not known |
| PACTOR | levels 1 to 4 | levels the station allows | air · not reported | P4dragon 2.45.00 |
| Sabir | wire version 3 | wire version 3 | not reported | this release |
| HF packet, 300 baud | AX.25, FX.25 and IL2P draft 0.6 | all three | bench · Dire Wolf 1.8.1 | Dire Wolf 1.8.1 |
| OHFD | as 0.7.0-beta.6 | 0.7.0-beta.6 to 0.7.1-beta.2, plus earlier releases for beacons, telemetry and text | bench · 0.6.2-beta.3 / air · not reported | 0.7.1-beta.2 |
| JS8 | all speeds | no version on the air | not reported | 3.0.3 |
| FreeDV | RADE V2 | FreeDV 3.0.0 | air · not reported | 3.0.0 |
| NORA | NORA V2 | nora-vocoder V2 | air · not reported | not known |
| PACE | PACE V1 | pace-vocoder V1 | air · not reported | not known |
| HFDL | all eight modes | no version on the air | bench · dumphfdl 1.7.0 | dumphfdl 1.7.0 |

## Published standards

| Mode | Edition |
|---|---|
| OHF 2800 | 0.7 |
| SITOR and NAVTEX | ITU-R M.625-4, M.476-5 and M.540-2 |
| Maritime DSC | ITU-R M.493-16 |
| 2G ALE | MIL-STD-188-141B appendix A |
| Military data | MIL-STD-188-110B, 110C appendix D in 3 kHz, STANAG 4285, 4481 edition 1, 4529, 4539 and 5066 edition 1.2 |

## Limits

- **Data2G** — Stations running 0.x cannot connect. If a station refuses a call, the screen gives its reason.
- **Aether HF** — If the link versions differ, the screen gives both numbers. The dense 2300 Hz speeds are unavailable.
- **Mercury** — Versions 1.9.21 to 1.9.27 cannot connect. Version 1.9.20 connects but the transfer fails. An incoming call with a different protocol revision shows both numbers. Contacts with hfmodem use neither compression nor encryption.
- **Ion HF** — 500 Hz links and Ion Net are unavailable. Tests have been on the bench only.
- **ARDOP Burst** — For older stations, hfmodem leaves out tone format 42. Mail has moved at 500, 1000 and 2000 Hz. Tests at 2400 Hz are simulations.
- **PACTOR** — Level 2 has carried data but no complete message. At level 4 the other station sometimes leaves without confirming the close.
- **Sabir** — Use the same hfmodem release at both ends.
- **HF packet, 300 baud** — Tests have been on the bench only.
- **OHFD** — Stations running open-hf-2800 before 0.7.0-beta.6 read balloon, weather, position, raw and long-callsign messages differently.
- **JS8** — Tests are simulations.
- **FreeDV** — FreeDV 2.x uses other modes.
- **NORA** — NORA V1 and V2 cannot hear each other.
- **HFDL** — Transmission tests are simulations.
- **SITOR and NAVTEX** — SITOR-A tests are simulations.
- **Maritime DSC** — hfmodem does not answer distress calls automatically.
- **2G ALE** — 3G and 4G ALE are unavailable.
- **Military data** — The maximum bandwidth is 3 kHz. Later editions of STANAG 5066 add channel sharing, which hfmodem does not support.
