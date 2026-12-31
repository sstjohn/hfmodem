<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Documentation

Operator guides, protocol references and recorded results. hfmodem is the
first open-source PACTOR-3 modem.

Project contact: [hfmodem@ssj.lol](mailto:hfmodem@ssj.lol).

## Modes

Check [which modems hfmodem works with on the air](COMPATIBILITY.md) by mode and version.

| Mode | Release status | Implementation | Guide |
|---|---|---|---|
| PACTOR | Beta (1, 3 and 4); experimental (2) | shrike | [PACTOR guide](viz/pactor-explained.html), [PACTOR-4 protocol and PRNG](viz/pactor4-explained.html), [PACTOR-4 status](STATUS.md#pactor-4) |
| VARA | Beta | kestrel | [VARA](viz/vara-explained.html) |
| ARDOP | Beta; alpha (Burst) | besra | [ARDOP](viz/ardop-explained.html), [Burst](protocols/ardop/22-BURST.md) |
| Mercury | Alpha | osprey | [Station setup and waveforms](implementation/mercury/MODEM.md) |
| Data2G | Beta | goshawk | [Station use and mode coverage](implementation/data2g/MODEM.md) |
| MODEM73 | Alpha | modem73 | [AX.25, mail and chat](CONSOLE.md#modem73) |
| OHF 2800 | Alpha | aplomado | [Mail and chat](CONSOLE.md#ohf-2800) |
| Robust Packet | Experimental | brubru | [Illustrated guide](viz/robust-packet-explained.html), [waveform](protocols/robust-packet/waveform.md), [framing](protocols/robust-packet/framing.md), [link boundary](implementation/robust-packet/link.md), [station](implementation/robust-packet/station.md) |
| HF packet | Experimental | brubru | [HF packet](hf-packet.md) |
| RTTY, SITOR and NAVTEX | Alpha; experimental (SITOR-A) | lanner | [Illustrated text-mode guide](viz/rtty-explained.html), [implementation](implementation/sitor/README.md), [SITOR-A contacts](protocols/sitor/SITOR-A.md) |
| MIL-STD-188-110, STANAG waveforms, 2G ALE and HF selcall | Alpha | bateleur | [Illustrated STANAG and military-waveform guide](viz/stanag-explained.html), [host interfaces](implementation/bateleur/README.md), [ALE and selcall console](console-hflink.md) |
| Maritime DSC | Experimental | bateleur | [Calls and distress alerts](protocols/bateleur/DSC.md) |
| 3G ALE fast link setup | Experimental | bateleur | [Calls only](protocols/bateleur/FLSU.md) |
| WWV and WWVH time signals | Experimental | melierax | [Time signals](clock.md) |
| NCDXF beacons | Experimental; receive only | melierax | [Beacons](beacons.md) |
| Aether HF | Beta | kite | [Aether HF](console-radiopost.md#aether-hf) |
| Ion HF | Experimental; not yet used on the air | kahu | [Ion HF](CONSOLE.md#ion-hf) |
| HFDL, as an aircraft or a ground station, and aviation SELCAL | Experimental | peregrine | [HF data link](protocols/hfdl/HFDL.md), [aviation SELCAL](protocols/selcal/SELCAL.md) |
| JS8 | Experimental | harrier | [JS8](protocols/harrier/JS8.md) |
| FT8 | Alpha | harrier | [FT8 and WSPR](protocols/harrier/FT8-WSPR.md) |
| WSPR | Beta | harrier | [FT8 and WSPR](protocols/harrier/FT8-WSPR.md) |
| OHFD | Beta | harrier | [OHFD](protocols/harrier/OHFD.md) |
| Sabir | Experimental | sabir | [Experimental mode](viz/sabir-explained.html) |
| Voice and CW | Alpha | macagua, merlin | [Supervised contacts](CONSOLE.md#voice-and-cw) |
| RADE V2, NORA V2 and PACE V1 | Experimental | caracara | [Digital voice contacts](CONSOLE.md#digital-voice) |

[Compare the modes](viz/flock-compared.html) to choose one for a contact, by reach, width,
speed, modulation, coding and repeats. [Recorded evidence](../evidence/README.md) and [implementation evidence](STATUS.md) record completed
transfers, independent decodes and simulation results.

## Running hfmodem

Start with [console setup](CONSOLE.md#install-and-exchange-mail)
and [Use your own radio](YOUR-RADIO.md).
Run `hfmodem mail` to [read and send mail](MAIL.md) or follow the
[CHAT quickstart](CONSOLE.md#chat-quickstart-over-vara).

| Subject | Reference |
|---|---|
| Station mail, delivery and collection | [Mail](MAIL.md) |
| Board mail and sign-in | [BBS](BBS.md#board-mail) |
| RadioPost accounts and calls | [RadioPost](console-radiopost.md) |
| Winlink gateways and peer calls | [Winlink](console-mail.md) |
| PACTOR-3 mail and campaigns | [P3 operation](pactor3-operation.md) |
| PACTOR-4 mail | [Opening](pactor4-entry.md), [mail operation](pactor4-mail-experiment.md) |
| Robust PACTOR connect | [Setup](pactor-robust.md) |
| Receive-only PACTOR unproto | [PACTOR CHAT monitor](pactor-unproto.md), [RUP](rup-rx.md) |
| Console setup, operator data and logbook | [Operator guide](CONSOLE.md) |
| Station setup and operation | [Station setup](STATION.md), [service and ownership](README-station.md) |
| Separate CW and digital callsigns | [Identification options](IDENTIFICATION.md) |
| [CHAT specification](protocols/chat/README.md), passive QSO following and VMail | [Quickstart and commands](CONSOLE.md#chat-quickstart-over-vara) |
| Supervised voice and CW | [Contact commands](CONSOLE.md#voice-and-cw) |
| VARA transmit calibration | [Calibration](CONSOLE.md#vara-transmit-calibration) |
| A contact went wrong: send it to the developers | [Contact reports](REPORT.md) |
| Single-mode receive monitoring | [Console monitor](console-monitor.md) |
| What a monitor hears in a recording, as JSON | [Monitor JSON](monitor-json.md) |
| Mode announcements, sent and read | [RSID](rsid.md) |
| Setting the clock from WWV, and sending a time signal | [Time signals](clock.md) |
| Hearing FT8 and WSPR | [FT8 and WSPR](protocols/harrier/FT8-WSPR.md) |
| Slow beacons that need no clock | [OHFD](protocols/harrier/OHFD.md) |
| Automatic ALE, calls and native text; selcall and paging | [HFLINK console](console-hflink.md) |
| Find and call mail stations | [ALE mail gateway](ale-mail.md) |
| Application and modem hosts | [Host compatibility](HOST-COMPATIBILITY.md), [Winlink Modem Host Interface](WMHI.md) |
| Station files | [Configuration](CONFIG.md) |
| Shared components and mode implementations | [Architecture](../ARCHITECTURE.md) |

## Technical references

| Subject | Reference |
|---|---|
| PACTOR-4 framing, coding and PRNG | [Protocol guide](viz/pactor4-explained.html), [packet framing](protocols/pactor/pactor4-framing.md), [PRNG](protocols/pactor/pactor4-prng.md), [C2 recipes](protocols/pactor/pactor4-c2-derivation.md) |
| PACTOR generation selection | [Capability negotiation](protocols/pactor/pactor-capability.md) |
| PACTOR payload cipher | [Plug-in interface](protocols/pactor/pactor-payload-cipher.md) |
| PACTOR implementation inputs | [Constants, coding and permutation map](protocols/pactor/implementation-constants.md) |
| VARA implementation inputs | [Constants and high-speed waveform map](protocols/vara/implementation-constants.md) |
| Sources and strength of evidence | [Evidence tiers](protocols/EVIDENCE.md) |
| Classic bulletin board (BBS) | [Note](BBS.md) |

The comparison, PACTOR, VARA and ARDOP figures are checked against their source
data by `docs/viz/tools/build.py --check`. Sabir illustrations and recorded simulation
results are maintained separately. Robust Packet, STANAG and text-mode guides use implementation-derived schematic data checked by the site tests. The PACTOR-4 guide includes offline waveform renders and permutation construction recipes. All nine illustrated guides can be opened offline.
