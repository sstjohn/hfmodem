<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# On-air checklist: PACTOR

Work through this page before a first PACTOR call from a new station. For
installation and commands see the [console guide](CONSOLE.md); for radio and
keying setup, the [station guide](STATION.md); for results by mode,
[status](STATUS.md).

## Select the radio

Select the radio with `HFMODEM_RIG=ftdx10` or `--rig ftdx10` where offered;
use `ft891` for the FT-891. `HFMODEM_STATION` selects the station TOML. Explicit
CAT/PTT and device options take precedence over the selected profile.

| Radio | Hamlib model | CAT | Audio | Station settings |
|---|---|---|---|---|
| FTDX10 | 1042 | 38400 baud | Built-in USB codec | `[rig.profiles.ftdx10]`, `[audio.chains.ftdx10_usb]` |
| FT-891 | 1036 | 38400 baud | External interface | `[rig]`, `[audio]` |
| X6100, receive | 3087 | 19200 baud, CI-V | USB codec on the same cable | `[rig.profiles.x6100]`, `[audio.chains.x6100_usb]` |

Set `[station] transmit = false` with the X6100. Use your own serial endpoints:
`ls /dev/cu.*` on macOS, `ls /dev/serial/by-id/*` on Linux. The FT-891 and FTDX10
key through a separate PTT line; `--ptt-port` overrides the endpoint derived from
`--serial`.

Measure drive, input gain and latency at your own station. Without them, hfmodem
uses provisional settings and prints a warning.

## Before the first call

1. **Free the CAT port.** One process owns it at a time. Stop any `rigctld`,
   logger or scanner that holds it.
2. **Tune the antenna** for the band, and set the power you intend to use.
3. **Set the receive level.** Received audio should sit near −18 dB RMS with no
   clipped samples. A saturated input looks like a working radio that decodes
   nothing. The modem prints `RX level … receiver may be DEAF` when the level is
   too low.
4. **Check the dial.** A gateway list gives the channel centre. The USB dial is
   the centre minus 1500 Hz.
5. **Preview the call.** Console commands take `--dry-run`: they print the
   resolved station, dial and options, and key nothing.
6. **Run the preflight.** It prints the keying line and method, and measures how
   long the radio takes to key. Read that line before you arm the station.
7. **Stay at the radio**, with its power switch in reach. The watchdog limits
   key-down time, but [a process that dies](STATION.md#key-release-when-a-process-dies)
   may leave the radio keyed.

## Reading the result

- A connect is confirmed when the gateway's reply decodes with zero bit errors.
- An acknowledged packet is one the gateway decoded. Acceptance, destination
  delivery and a confirmed link close are separate results.
- Each session records its received audio and decoded events, so a call can be
  replayed with `--replay`.
- After an attempt without a confirmed close, wait at least three minutes before
  calling the same peer again.

See [PACTOR-3 operation](pactor3-operation.md) and the
[PACTOR-4 mail arms](pactor4-mail-experiment.md) for mail calls, and the
[limits](STATUS.md#limits) of each mode.
