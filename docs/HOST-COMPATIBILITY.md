<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Application and modem hosts

Host support:

| Mode | Host interfaces | Scope |
|---|---|---|
| PACTOR | PTC serial, managed serial | Native PACTOR contacts, terminal and host mode, scanner holds, CW identification and recovery of unconfirmed data |
| VARA | Command/data TCP, managed TCP, optional KISS | Calling and answering, TEXT/FILES/OFF compression, chat, CQ, beacons and UI broadcasts |
| ARDOP | Command/data TCP, managed TCP | Calling and answering; legacy Trimode CONNECT syntax; [Burst](protocols/ardop/22-BURST.md) |
| Mercury | Command/data TCP | Calling and answering, chat, CQ; see [the modem](implementation/mercury/MODEM.md) |
| Data2G, Aether HF, Ion HF | Command/data TCP | VARA's commands; [Data2G](implementation/data2g/MODEM.md), [Aether HF](console-radiopost.md#aether-hf), [Ion HF](CONSOLE.md#ion-hf) |
| Robust Packet | KISS TCP, Tracker serial, AGWPE TCP, managed Tracker | Raw frames through KISS; connected AX.25 through Tracker and AGWPE; `host = "mail"` runs hfmodem's Winlink or RadioPost client in process |
| Bateleur | Command/data TCP, STANAG 5066 node TCP | [Host interface](implementation/bateleur/HOST-API.md), [S5066 node](implementation/bateleur/S5066.md) |
| ALE | Text TCP | [ALE host](implementation/bateleur/ALE-HOST.md) |
| Selcall | Text TCP | [Calls and pages](protocols/bateleur/SELCALL.md) on a held channel |
| Maritime DSC | Text TCP | [Calls and distress alerts](protocols/bateleur/DSC.md) on a held channel; alerts and urgency calls off by default |

VARA, ARDOP, PACTOR, Mercury, Data2G, Aether HF, Ion HF, OHF 2800 and MODEM73 also offer the experimental
[Winlink Modem Host Interface](WMHI.md), each on ports of its own or all of them on one pair.

The station supplies the modem and radio ownership. Standalone development
hosts may use loopback. Check the startup report before attaching an application.
See [configuration](CONFIG.md) and [station operation](README-station.md).

In recorded host sessions, each `MYCALL` is answered five seconds later with
`REGISTERED` and the calls (bare `REGISTERED` when speed limited), then
`ENCRYPTION DISABLED` unless a
payload cipher is installed. A link without a cipher reports `UNENCRYPTED LINK`
just before `CONNECTED`. `IAMALIVE` follows every 60 seconds from attachment.

VARA defaults to TEXT; legacy `COMPRESSION ON` selects TEXT. Compression changes
require an idle contact.

The VARA command port takes a line as sent: a
lowercase verb, a doubled or trailing space, `BW 500` and `CONNECT a b X` answer
`WRONG`. `MYCALL` takes up to five calls of one to eight letters and digits with
an optional SSID of 1 to 19 or T, R, X or L; a sixth call or an invalid one
answers `WRONG`, then `OK`, and the valid calls stand. `-T`, `-R`, `-X` and `-L`
pack as SSIDs 16 to 19, and `CONNECTED` names the caller as packed (`-01` as `-1`);
the link is keyed to each call as dialled. `DRIVELEVEL n`,
`RETRIES n`, `IGNOREKISSDCD ON|OFF` and `GATEWAY ON|OFF` answer `OK` and change
nothing: the station owns drive level and retries. `TUNE n` and `TUNE OFF`
answer `OK` without keying, and `TUNE ?` reports the last level, `TUNE -5` at
first. `VERSION` answers `VERSION 4.9.0.KestrelOpen`. An empty line has no
answer.

MYCALL replies are one exchange per command, with an extra reply line on
rejection: idle `MYCALL N0/CALL`, `MYCALL N0CALL-0`, `MYCALL N0CALL-20`,
`MYCALL N0CALLXYZ`, `MYCALL A B C D E F` and `MYCALL  N0CALL` each produce
`WRONG\rOK\r`. Bare `MYCALL` produces only `WRONG\r`. Both replies belong
to MYCALL; the next command has its own reply, as the recorded
replies in `test_host_recorded_replies.py` show. The registration and heartbeat
lines described above are asynchronous notifications, not command
acknowledgements. A MYCALL refused while linked gets a single WRONG.

Pat-Vara v1.2.0 (`vara/vara.go`, `writeCmd`, `cmdListen`, `handleCmd`) writes commands
without waiting for an acknowledgement, splits incoming CR-delimited messages and
ignores ordinary OK/WRONG messages. It does not pair one such reply with each startup
command, so WRONG then OK does not shift its command accounting. hfhost consumes
MYCALL through OK, retains WRONG as the command result, and exposes every reply
through `command_replies` for conformance evidence. Bare MYCALL, linked refusals and
ARDOP retain single-reply handling.

PTC supports MYLevel 1 to 4 and defaults to 3. `C !CALL` makes an ordinary
longpath call on 1.4 s and 4.2 s cycles in PACTOR-1 to PACTOR-4. Robust Connect
cannot use longpath. At MYLevel 4 the station asks for PACTOR-4 on Normal,
Robust and longpath calls, accepts a lower grant and grants PACTOR-4 when
called. If a station leaves the request unanswered until MAXError, call it at
MYLevel 3. MYLevel 2 runs the station as a PACTOR-2-only modem: it never
announces, grants or follows PACTOR-3 or PACTOR-4, and status byte 2 reports
level 2 once the link is in PACTOR-2. A Robust call needs MYLevel 2 or higher, and AES is refused.

From ARDOP 2, besra provides [Burst](protocols/ardop/22-BURST.md) with `BURSTCALL`, on by default. `VERSION`
answers `hfmodem-` and the version, then one word for each feature a host may ask for:
`ARQCALLMAX=30`, `CALLREADY=1`, `BURSTCALL=1` and `BURSTCALLMAX=30` while Burst is on, and `WMHI=<port>`
while [WMHI](WMHI.md) is. A host that looks for ARDOP_Win by name treats besra as an older modem.
FM, digipeater, radio-control and window commands of ARDOP 2 draw a `FAULT`, as do
`NEWCHANNEL` and `STARTREADY`, which need a busy detector.

Windows adapters expose the VARA and ARDOP TCP launch contracts and PTC/Tracker
serial streams. They require a supervised application and an authenticated
managed station host. They open no radio or audio hardware themselves.

Pat mail checks use a local PTC pseudo-terminal, an ARDOP waveform simulation
and an AGWPE frame fixture. For the PACTOR port, [build Pat v1.1.0 or v1.0.0
with the ptc-go patches](README-pat.md#pactor) and select the binary with
`--pat-bin`. The driver accepts both serial transport names, splits CRC frames,
drains data on disconnect and supports macOS pseudo-terminals.

Native Windows checks cover application startup, attachment and binary component
exchanges. Complete Winlink Express mail, stock SCS peers and physical-radio
timing are outside these checks.

Dated reports under `docs/compatibility/spec/` keep the individual results.
