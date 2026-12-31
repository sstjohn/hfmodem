<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Status

<a id="implementation-evidence"></a>

Where each modem stands. The table gives every mode's status and the strongest test it has
had. A section on each modem follows, in the same order, with its guides. The limits are at
the end.
Check [which modems hfmodem works with on the air](COMPATIBILITY.md) by mode and version.

## Every mode

The status is one of three:

- **Beta** modes have carried mail both ways on the air.
- **Alpha** modes work in tests, and have few or no contacts on the air.
- **Experimental** modes are new or incomplete, and may change.

The last column uses three words:

- **On the air** is a signal exchanged with, or heard by, another station's receiver. The
  [logbook](https://hfmodem.ssj.lol/) has the contacts.
- **Recordings** are other stations' signals, decoded from audio.
- **Simulation** is hfmodem on both ends of simulated audio.

Mail and chat:

| Mode | Modem | Status | Tested |
|---|---|---|---|
| PACTOR-1 | shrike | Beta | On the air: mail both ways |
| PACTOR-2 | shrike | Experimental | On the air: data packets |
| PACTOR-3 | shrike | Beta | On the air: mail both ways |
| PACTOR-4 | shrike | Beta | On the air: mail both ways |
| VARA | kestrel | Beta | On the air: mail and chat both ways |
| ARDOP | besra | Beta | On the air: mail both ways |
| ARDOP Burst | besra | Alpha | On the air: mail both ways |
| Data2G | goshawk | Beta | On the air: mail sent |
| Mercury | osprey | Alpha | On the air: mail sent |
| Aether HF | kite | Beta | On the air: RadioPost mail both ways |
| Ion HF | kahu | Experimental | Simulation, with another program |
| OHF 2800 | aplomado | Alpha | Simulation at 500 and 2800 Hz |
| Robust Packet | brubru | Experimental | Recordings |
| HF packet | brubru | Experimental | Simulation, with another program |
| Sabir | sabir | Experimental | On the air: beacons |

Other digital modes, voice and CW:

| Mode | Modem | Status | Tested |
|---|---|---|---|
| MODEM73 | modem73 | Alpha | Simulated contacts, mail and BBS |
| WSPR | harrier | Beta | On the air: beacons sent |
| FT8 | harrier | Alpha | Recordings |
| JS8 | harrier | Experimental | Simulation |
| OHFD | harrier | Beta | On the air: beacons both ways |
| RTTY, SITOR-B and NAVTEX | lanner | Alpha | Simulation |
| SITOR-A | lanner | Experimental | Simulation, with another program |
| MIL-STD-188-110 | bateleur | Alpha | Recordings |
| STANAG 4285, 4529, 4539 and 5066, and FSK | bateleur | Alpha | Simulation |
| 2G ALE | bateleur | Alpha | On the air: soundings both ways |
| HF selcall | bateleur | Alpha | Recordings |
| Maritime DSC | bateleur | Experimental | Recordings |
| 3G ALE fast link setup | bateleur | Experimental | Recordings |
| HFDL and aviation SELCAL | peregrine | Experimental | Recordings |
| WWV and WWVH time signals | melierax | Experimental | Recordings |
| NCDXF beacons | melierax | Experimental | Recordings |
| Voice | macagua | Alpha | Simulation |
| RADE V2 | caracara | Experimental | Simulation, with another program |
| NORA V2 | caracara | Experimental | Simulation |
| PACE V1 | caracara | Experimental | Simulation, with another program |
| CW | merlin | Alpha | Simulation |

## PACTOR

shrike runs PACTOR-1, 2, 3 and 4, for mail, chat and the BBS. [Capability
negotiation](protocols/pactor/pactor-capability.md) describes how a link chooses its
generation, and the [mode guide](viz/pactor-explained.html) how each one works.

### PACTOR-1

PACTOR-1 opens an ordinary link and is what a link falls back to. It halves its rate, or asks the
other station to, when packets fail.

### PACTOR-2

`--p2-mail` runs mail with PACTOR-2 as the highest generation. Three stations have answered it
with changeovers and data packets. [PACTOR-2
mail](implementation/pactor/pactor2-mail.md) lists what is covered.

### PACTOR-3

PACTOR-3 is what `console pactor fly` uses unless told otherwise. It has six speed
levels, in short and long cycles. [P3 operation](pactor3-operation.md) ·
[Robust connect](pactor-robust.md).

### PACTOR-4

PACTOR-4 sends and receives Winlink mail through SCS gateways, with break-in, speed changes in
both directions and long frames. `--p4-mail` selects it.

| Direction | Frames |
|---|---|
| Receive | Chirp, changeover, normal shorts, and normal longs at SL5–10 |
| Transmit | Robust-short entry and controls, robust longs at SL2/3 SF16 and SL4 SF8, chirp, changeover, and normal shorts and longs through SL10 |

[Opening](pactor4-entry.md) · [Mail operation](pactor4-mail-experiment.md) ·
[Protocol guide](viz/pactor4-explained.html) ·
[Packet framing](protocols/pactor/pactor4-framing.md).

### Receive-only unproto

`console pchat monitor` reads PACTOR-1 broadcasts and Robust Unproto beacons. Its reception is
tested on recordings. [PACTOR CHAT monitor](pactor-unproto.md).

## VARA

kestrel runs VARA at 500, 2300 and 2750 Hz, on speed-limited links and high-speed ones, for
mail, chat and the BBS. It has saved a gateway's bulletin on the air.

[Mode guide](viz/vara-explained.html) · [Chat](CONSOLE.md#chat-quickstart-over-vara) ·
[BBS files](VCHAT-BBS.md).

## ARDOP

besra runs ARDOP for mail, chat and the BBS. All 59 frame types decode both ways against
ardopcf. Burst, the OFDM mode of ARDOP 2, is on by default; it has carried mail at 500, 1000
and 2000 Hz.

[Mode guide](viz/ardop-explained.html) · [Burst](protocols/ardop/22-BURST.md).

<a id="mercury-data2g-aether-hf-and-js8"></a>

## Data2G

goshawk runs Data2G at 500, 1200 and 2300 Hz for mail, chat and the BBS. It has sent
mail at 500 and 2300 Hz.

[Station use and waveforms](implementation/data2g/MODEM.md).

## Mercury

osprey runs Mercury at 500, 2300 and 2750 Hz for mail, chat and the BBS. It has sent
mail at 500 Hz.

[Station setup and waveforms](implementation/mercury/MODEM.md).

## Aether HF

kite runs Aether HF at 500 and 2300 Hz for RadioPost and Winlink mail, chat and the BBS. It has
sent RadioPost mail at 500 Hz and received it at 2300 Hz.

[Aether HF](console-radiopost.md#aether-hf).

## Ion HF

kahu runs Ion HF at 2450 Hz for mail, chat and the BBS. It has exchanged messages of 1 and 10 kB
with the Ion HF program in simulation, with either one calling. It has not yet been used on the air.

[Ion HF](CONSOLE.md#ion-hf).

## OHF 2800

aplomado runs [OHF 2800](CONSOLE.md#ohf-2800) at 500 and 2800 Hz. Two hfmodem
stations have exchanged Winlink and RadioPost mail, chat and files and played
Zork on the BBS over simulated audio. On-air use remains untested.

## Robust Packet (brubru)

brubru sends and receives Robust Packet, with KISS, Tracker and AGWPE hosts for other programs.
It carries Winlink and RadioPost mail, chat and the BBS. It decodes four published frames from three
stations. Chat and mail are tested in simulation, including Winlink with Pat.

[Mode guide](viz/robust-packet-explained.html) ·
[Waveform](protocols/robust-packet/waveform.md) ·
[Station attachment](implementation/robust-packet/station.md) ·
[Chat and BBS](CONSOLE.md#robust-packet-chat-and-bbs).

## HF packet (brubru)

HF packet at 300 baud is **experimental** and has not yet been tried on the air. It covers
receiving plain AX.25, FX.25 and IL2P, APRS reports in words, chat and the BBS in `console chat`,
APRS sending, and the packet hosts. Over simulated audio two stations have connected, played a
game on the board and exchanged an acknowledged APRS message. Dire Wolf 1.8.1 reads all three
forms from this modem, and this modem reads all three from Dire Wolf.

[HF packet](hf-packet.md)

## Sabir

Sabir's protocol and wire format may still change. Its 40 m beacons have been
decoded from receivers 103 and 302 miles away, two speeds at each. Two-way sessions, retransmission, turn-taking and data transfer
run in simulation. The station answers Sabir calls for chat, the BBS and mail.
Two simulated stations have exchanged chat and Winlink mail.

[Mode guide](viz/sabir-explained.html) ·
[Release notes](implementation/sabir/RELEASE-NOTES.md).

## MODEM73

[MODEM73](CONSOLE.md#modem73) carries AX.25 contacts, chat, Winlink,
RadioPost and BBS sessions on HF. Two simulated stations exchanged mail
both ways at 0 and +6 dB on steady and fading paths. The monitor reads
ROBUST, MFSK and OFDM through QAM16. A connected contact with another
implementation remains untested.

<a id="ft8-and-wspr-harrier"></a>

## FT8, WSPR and JS8 (harrier)

harrier monitors all three and sends in the right slot. FT8 contacts are typed at the
terminal. JS8 carries chat and the BBS. On public recordings harrier read 94% of the FT8
messages listed for them and 88% of the WSPR spots.

[FT8 and WSPR](protocols/harrier/FT8-WSPR.md) · [JS8](protocols/harrier/JS8.md).

## OHFD (harrier)

harrier monitors all three speeds at once and sends beacons, singly or in a series. In
simulation it and open-hf-2800, the program of the mode's author, read each other. On the air on 20 m,
hfmodem has heard other stations and been heard by them.

[OHFD](protocols/harrier/OHFD.md).

## Lanner: RTTY, SITOR and NAVTEX

lanner monitors RTTY, SITOR-B and NAVTEX, and makes RTTY contacts typed at the terminal.
SITOR-A is a two-way station that also reaches chat and the BBS. In simulation it completes
contacts with an independent AMTOR program, whichever calls.

[Mode guide](viz/rtty-explained.html) · [Implementation](implementation/sitor/README.md) ·
[SITOR-A](protocols/sitor/SITOR-A.md).

## bateleur

bateleur carries military data waveforms, ALE, selcall, maritime DSC
and 3G ALE fast link setup. Each has a station
lane and a host port for other programs.

| Mode | What runs | Measurements |
|---|---|---|
| MIL-STD-188-110 serial | 75–4800 bit/s, rate and interleaver read from the preamble | [Serial](implementation/bateleur/README.md#simulation-measurements) |
| MIL-STD-188-110 39-tone | 75–2400 bit/s | [39-tone](protocols/bateleur/TONE39.md#simulation-measurements) |
| MIL-STD-188-110 16-tone | 75–2400 bit/s | [16-tone](protocols/bateleur/TONE16.md#how-it-is-tested) |
| MIL-STD-188-110C appendix D | Waveforms 0–13 in 3 kHz, 75–16000 bit/s | [WBHF](protocols/bateleur/WBHF.md#measured-performance) |
| MIL-STD-188-110A "mod" | Receive only, as channel bits | [Mod](protocols/bateleur/MOD110.md) |
| STANAG 4285 | 75–3600 bit/s | [4285](implementation/bateleur/README.md#simulation-measurements) |
| STANAG 4529 | 75–1800 bit/s in 1240 Hz | [4529](protocols/bateleur/S4529.md) |
| STANAG 4539 | 3200–12800 bit/s | [4539](protocols/bateleur/S4539.md#simulation-measurements) |
| STANAG 5066 | The link layer over any of these, annexes A–C | [5066](implementation/bateleur/S5066.md#how-it-is-tested) |
| Binary FSK | 50–1200 Bd at 850, 170 and 85 Hz shifts | [FSK](protocols/bateleur/FSK.md) |
| 2G ALE | Scanning, sounding, calls, and AMD, DTM and DBM text | [ALE](implementation/bateleur/ALE.md#interoperability-evidence) |
| HF selcall | 4-digit and 6-digit calls and pages | [Selcall](protocols/bateleur/SELCALL.md#measured) |
| Maritime DSC | Calls on the MF and HF marine channels | [DSC](protocols/bateleur/DSC.md#evidence) |
| 3G ALE fast link setup | Calls sent and read; no linking or traffic | [FLSU](protocols/bateleur/FLSU.md#performance) |

[Mode guide](viz/stanag-explained.html) · [Host interface](implementation/bateleur/HOST-API.md) ·
[ALE and selcall console](console-hflink.md).

<a id="hfdl-peregrine"></a>
<a id="aviation-selcal-peregrine"></a>

## HFDL and aviation SELCAL (peregrine)

peregrine is an aircraft or a ground station on an HFDL channel, and calls aircraft by SELCAL
or hears them called. It read 73 recorded HFDL bursts, of which dumphfdl reads 59, and 84 of 85
recorded SELCAL calls. dumphfdl reads what it sends at every HFDL rate.

[HFDL](protocols/hfdl/HFDL.md) · [Aviation SELCAL](protocols/selcal/SELCAL.md).

## WWV and WWVH

melierax reads the time code and can set the computer's clock from it. It also sends a time
signal of its own. It decodes five off-air recordings, three of them made at a known time.

[Time signals](clock.md).

## NCDXF beacons

`console beacon monitor` shows which of the eighteen beacons are heard, and at what power. It
reads the callsign in 14 of the 18 recordings that the beacon project publishes. The
simulated sensitivity and false alarm rates are on the page about it.

[Beacons](beacons.md)

## Voice and CW

macagua recognizes and synthesizes speech on SSB. caracara carries the same speech
over FreeDV's RADE V2, NORA V2 and PACE V1. merlin sends and reads CW. All draft replies in a contact terminal, and the operator approves each over.

[Operator guide](CONSOLE.md#voice-and-cw).

<a id="source-records"></a>

## Test records

Results that have no page of their own:

- **PACTOR-1:** a payload reached the other host byte for byte over virtual audio, read by an
  independent decoder. Frozen-counter and altered payloads were refused.
- **PACTOR-3:** over virtual audio a reference decoder reads the start of the payload at all
  six speed levels, with a wider lock search at SL1 and SL2. In a station summary of 68 calls,
  four reached a grant and two of those a decoded entry packet.
- **VARA:** a passive receiver decoded chat at L5, L6 and L7 on 20 m at 500 Hz on October 24,
  2026, from forwarded VMail between unknown stations. In a Michigan KiwiSDR recording of a
  KC9GHZ call on 7103.5 kHz, all 41 connect tones were read.
- **ARDOP Burst:** the 9,035-byte message sent through NS0A at 2.0 kbit/s on December 24, 2026
  went 163 miles.

## Release qualification

A release needs Python 3.13 or later and must pass its software tests on macOS and Linux with
the same files. No radio is needed; a station check is optional and recorded separately. GitHub
runs the portable part of the suite, without the slow, timed, corpus and hardware tests.
`publish/README.md` has the commands and what counts as a pass.

## Limits

- **PACTOR:** gateway acceptance, delivery and a confirmed close are separate results. A local
  timeout does not show that the other station closed.
- **PACTOR-2:** no mail transfer is recorded.
- **PACTOR-4:** a send can end without a confirmed close. SCS gateways have taken longs up to
  SL8; SL9 and SL10 are tested on synthetic audio. A fade of about 400 ms that hides a packet
  head under our own transmission can cause an early reply.
- **Unproto:** PACTOR-1 text is the only text format read, and its application checks are
  unverified.
- **VARA:** the contacts do not cover every speed level. Serving BBS files is tested in
  software.
- **ARDOP Burst:** 2400 Hz is tested in simulation.
- **Sabir:** a carrier group masked during a session stays masked to its end.
- **bateleur:** Annex E framing, DTM, DBM, linking protection and STANAG 5066 are checked
  between hfmodem stations. ALE and selcall contacts are tested in simulation. The channel
  coding of 188-110A "mod" is unknown.
- **peregrine:** what it transmits is tested in simulation.
- **melierax:** the time signal it sends is read back in simulation. The X6100's audio delay is unmeasured; see [Accuracy](clock.md#accuracy).
