<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Find a mail station by ALE

Add scheduled ALE scans to the multimode listener to exchange
[Winlink peer mail](console-mail.md), [personal RadioPost mail](console-radiopost.md)
and mail through a [RadioPost post office](radiopost-gateway.md).
Between scans the same radio answers ordinary calls for chat, the BBS
and the mail services you run. An arriving call, a contact or a transfer
holds the dial. The listener skips any scan time it misses.

Agree on a mail service, overlapping scan times, an ALE channel and a
working dial with a common modem. These exchanges have been tested in
simulation.

## Choose channels and times

Start with a working [station file](CONFIG.md). Keep the ordinary ALE host
disabled. Add the following tables or edit the ones already there. The numbers
are examples. List only USB dial frequencies in Hz that you intend to use
under automatic control. Check the [HFLINK channel plan](https://hflink.com/channels/)
before choosing pilots. Leave out `base` to listen without sounding.

```toml
[protocols.ale]
enabled = false
channels = [7102000, 10145500, 14109000]
base = true

[protocols.ale.options]
working = [14105000]
scan_minutes = [0, 1, 2, 20, 21, 22, 40, 41, 42]
mail = ["WL", "RP"]
peers = ["N0ABC"]

[protocols.aether]
enabled = true
host = "vara"
bandwidth = "500"
```

The example scans for three minutes starting at minutes 00, 20 and 40
of each UTC hour. Set both clocks to UTC and keep them within a second
of each other so the scan windows line up. The handover runs from the
received frames and needs no shared time signal. RadioPost can ask for
another signature if the clocks differ by more than ten minutes.

Use the station's plain call for ALE. A gateway answers individual calls
only. It leaves the pilot link after 45 seconds without a mail offer,
even if it hears other traffic.

## Choose mail and modems

List both services as shown or set `mail = "WL"` or `mail = "RP"`.
If you omit `mail`, set `[station] mail_system` to `"wl"` or `"rp"`.
The station needs an explicit choice. Install a RadioPost credential
before exchanging personal RadioPost mail.

List the plain calls to visit for queued messages in `peers`. Winlink
checks To and Cc. RadioPost checks accounts learned on previous direct
contacts. A registered gateway can also exchange its operator's mail
on that call. Set `gateways = ["N1CALL"]` with `peers = ["N1CALL"]`
to use it for all destinations. If the office uses an SSID, put the
SSID in `gateways` only, for example `gateways = ["N1CALL-5"]`. Any queued
RadioPost mail can then start a visit to that gateway. ALE accepts
an unsigned answer only for the exact call listed in `gateways` or
by `hfmodem rp peers`. Each service has its own queue and visit.

Enable the connected modems in the station file. The listener offers
only those it also runs on this radio. Set each `bandwidth` ceiling in
quotes. An unset ceiling gives ARDOP 2000 Hz, PACTOR 2500 Hz and each
other modem its narrowest [listed width](#exchange-order-wire-text).

For ARDOP a forced width such as `"500FORCED"` offers only legacy ARDOP
at that width. Set `burst = false` in `[protocols.ardop.options]` to
leave Burst out at every width.

Both stations check callsign lengths and the automatic control profile
for each dial and emission. The caller ranks the choices by estimated
speed using ALE SINAD and errors. The estimate uses a 3000-byte transfer
in slow fading, adjusted for bandwidth, with fixed rate estimates for
the two packet modes. The preview lists widths before any measurement.

## Preview and start

```sh
export HFMODEM_STATION="$PWD/station.toml"
hfmodem console chat --band 20 --dial 14105000 --ale --dry-run
```

Check the dial lists, automatic profile, power, key limit, scan minutes,
sound times in seconds past the hour and proposed messages. For W9SSJ the
example schedules sounds at 01:58, 21:58 and 41:58 past the hour. Each sends
the two-word address 22 times, taking 17.248 seconds. Three sounds take
51.744 seconds per hour, plus any identification, calls and traffic.
The callsign spreads the times across the available minutes. The radio
listens first. A busy pilot is deferred for a minute and waits for scanning
to resume if necessary. A delay leaves the next hour's times unchanged.

Set USB or PKTUSB on a radio that reports dial and mode. Set
`[station] transmit = true`. Remove `--dry-run` to start. The listener
uses automatic control and enables ordinary mail answering for the
selected services. The `wl mail listen` and `rp mail listen` commands
also take `--ale`. Add `--bbs-answer` for a configured BBS. To serve a
registered office use [`rp gateway run --ale`](radiopost-gateway.md#answer-calls).
Use `--modes` to limit the listener. Leave out `--quiet` and any initial
chat call. While ALE has the dial, wait for the listener to return before
typing commands or use `/quit` to stop.

## Run a dedicated scanner

Use `ale gateway` (also `hflink gateway`) to scan and handle only ALE
handoffs. Put all 60 minute numbers in `scan_minutes` for continuous
scanning. The scanner stays idle outside those minutes. To try a first
contact, name the plain ALE call and the mail service.

```sh
hfmodem console ale gateway --config station.toml --reach N0ABC --mail RP --dry-run
```

Replace `--dry-run` with `--execute` to run until Ctrl-C. You can omit
`--mail` with one service or a matching station `mail_system`.

A named call runs once, even with an empty queue. The station checks the
queue every 30 seconds while scanning and idle. A new message for a listed
peer starts a search. If mail still waits after a search, the station
tries again after an hour. Each failed search doubles the wait up to
24 hours. New mail starts a fresh search. RadioPost forwarding partners
use their own [calling windows](radiopost-forwarding.md).

## Read the reports

The terminal shows calls, heard stations, quality measurements, sounds,
AMD text, working channels, mail progress and reasons for returning to scan.
Read saved reports without taking the radio.

```sh
hfmodem console ale gateway --config station.toml --heard
hfmodem console ale gateway --config station.toml --heard N0ABC
```

Each row gives a callsign, dial, last reception in UTC, quality from 0 to 99
and the last ALE call result for that hour. A dash means no recorded attempt.
Quality is 50 plus SINAD in dB minus the ALE error measurement, rounded and
limited to that range. The second command also shows who reported hearing
N0ABC and how old the report is. Reports are unverified hints. They grant
no access, add no channels and never cause a call.

The station keeps a week of observations, up to 4096 station, dial and UTC
hour combinations and 4096 reported paths in `ale/CALL/heard.db` under
`HFMODEM_DATA_DIR`. Recent receptions near the
current hour and successful calls count more. A missed call lowers a score
briefly. Every listed channel remains eligible. Each search makes up to
three passes, waiting 30 then 60 seconds between passes. Each pass,
including the first, starts after an additional random wait of up to
20 seconds. This gives two stations with mail for each other a chance
to hear the first call.

## Run two radios

Use the separate devices and ports described in [Two radios, one station](BBS.md#two-radios-one-station).
Run the dedicated scanner on one radio. On the other use the listener
with `--ale`, `scan_minutes = []` and no `peers`. Both radios then take
the same lock while exchanging mail with a peer. Give each its own
station file, devices and capture directory. Use the same callsign, `HFMODEM_DATA_DIR` and absolute Winlink
`[station] mail_dir` on the same computer. Choose separate working dials
and plan for isolation between the radios. The scanner handles its own
handoffs.

## Exchange order-wire text

A gateway first makes a standard individual 2G ALE link. On a link with
one peer it sends a single AMD per frame to the in-link address `?@?`.
The following is a complete successful exchange.

```text
MAIL WL 6085E0 14105000 ION/2450 AETHER/500 HEARD?
READY 6085E0 14105000 AETHER/500 HEARD N1XYZ/64/0
GO 6085E0 14105000 AETHER/500
```

1. The caller sends `MAIL`, service, six uppercase hexadecimal digits to
   match replies, USB dial Hz and mode/width pairs in preference order.
   Use `WL` for Winlink and `RP` for RadioPost on the plain call. A
   gateway registered there also accepts `RP/0`. Both offers reach the
   same office and personal mail. For an office on an SSID use `RP/1`
   through `RP/15`. Append `HEARD?` to ask for recent direct receptions
   if it fits. End TIS. The digits provide no authentication.
2. The answerer chooses the first pair it permits and echoes the digits,
   dial and pair in `READY`, ending TIS. If asked, append `HEARD` and up to
   three space-separated CALL/QUALITY/AGE entries. Age is whole minutes.
   Use `-` for an empty list. To refuse send `NO 6085E0` ending TWAS.
3. The caller checks the reply against its own offer and sends `GO` with
   the same digits, dial and pair, ending TWAS. The answerer requires that
   match. Use uppercase ASCII, one space between fields, at most 90 characters.
   An ordinary ALE peer can ignore this text. Without agreement the caller
   closes the ALE link after 45 seconds.

When the list of full names would take the offer past 90 characters,
send letter and digit pairs in groups of four. The digit indexes
`200 500 1000 1200 2000 2300 2400 2450 2500 2750` Hz starting at zero.
For OHF 2800, `O0` means 2800 Hz and `O1` means 500 Hz.
For Sabir, `S0` means 1500 Hz, `S1` 500 Hz and `S9` 2750 Hz.
Skip unknown names, codes and unsupported combinations. Always spell
out the chosen pair in `READY` and `GO`. With these 24 choices, SINAD
25 dB and an ALE error reading of 1, the offer takes 87 characters.

```text
MAIL RP/10 6085E0 14105000 B6B4B2V9 A5V5T4B1 D5T2P8A1 D3V1M9T1 M5D1T0H1 M1R1I7P1 HEARD?
READY 6085E0 14105000 BURST/2400 HEARD -
GO 6085E0 14105000 BURST/2400
```

| Letter | Name | Widths in Hz |
| --- | --- | --- |
| A | AETHER | 500, 2300 |
| B | BURST (ARDOP Burst) | 500, 1000, 2000, 2400 |
| D | DATA2G | 500, 1200, 2300 |
| H | PACKET (HF packet) | 500 |
| I | ION | 2450 |
| M | MERCURY | 500, 2300, 2750 |
| N | MODEM73 | 2400 |
| O | OHF2800 | 500, 2800 |
| P | PACTOR | 500 (level 1), 2500 (up to level 3) |
| R | RPR (Robust Packet) | 500 |
| S | SABIR | 500, 1500, 2750 |
| T | ARDOP | 200, 500, 1000, 2000 |
| V | VARA | 500, 2300, 2750 |

JS8 and SITOR-A carry typed text. Mail needs a connected byte stream.

On the working dial both listen for three seconds
of clear channel. The answerer arms first. The original caller waits another
six seconds before calling in the chosen modem. This leaves about five
seconds for the answerer to decode the last frame and retune. The
connect limit is 90 seconds. After a lost agreement, a refusal, a busy
channel or a failed connect, the caller tries the next working dial on
the next pass, starting over at the first dial when needed.

The listener checks the home dial before answering ordinary calls again.
If the radio fails to tune or reports a different dial, the terminal
shows the problem and the listener retries every five seconds.

In Python, call `Gateway.reach(call)` on the ALE owner thread. With two
services and no station preference, pass the service as a second argument.
The future yields the connected `MailCall` or raises `ConnectionError`.
The station pumps and closes that call. `Gateway.who_can_reach(call)` returns
reported candidates with `via`, `quality` and `age_s`.
